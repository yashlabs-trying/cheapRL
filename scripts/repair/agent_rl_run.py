"""Real-model agent learning runs (Qwen2.5-0.5B-Instruct, LoRA, CPU).

Usage:
  python agent_rl_run.py pilot                      # base success + diversity per (G, T)
  python agent_rl_run.py train <name> key=value ... # one training run, writes results/repair/<name>.json

Every run: fixed task suite (seeded), frozen-model evaluation on dev + test,
training on the train split only, dev evaluation every `eval_every` steps,
final test evaluation once. Compute is recorded (tokens, CPU-seconds,
verification calls, wall time, peak RSS).
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time

import torch

from common import RESULTS, rss_mb, save
from cheaprl.benchmarks import agent_tasks as at
from cheaprl.inference.model import LocalModel
from cheaprl.training import agent_rl as ar
from cheaprl.training import tree_attention as ta
from cheaprl.training.grpo_hf import GroupData, group_advantages, independent_grpo_loss, packed_grpo_loss
from cheaprl.training.lora import inject_lora, lora_parameters

SUITE_SIZES = {"train": 48, "dev": 8, "test": 16}


def cpu_seconds() -> float:
    import psutil
    t = psutil.Process().cpu_times()
    return t.user + t.system


def load(seed: int, rank: int = 8):
    torch.manual_seed(seed)
    model = LocalModel()
    layers = inject_lora(model.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=rank, alpha=2 * rank)
    ta.register()
    return model, layers


def pilot(args):
    model, layers = load(0)
    ver = ar.Verifier()
    suite = at.build_suite(SUITE_SIZES)
    tasks = [t for t in suite["train"]][::3][:24]
    rows = []
    for G, T in [(8, 0.7), (8, 1.0), (8, 1.2), (16, 1.0)]:
        stats = {"G": G, "T": T, "groups": 0, "informative": 0, "succ": 0, "samples": 0, "unique": [],
                 "tokens": 0, "seconds": 0.0, "by_family": {}}
        for k, task in enumerate(tasks):
            prompt = ar.episode_prompt(model, ver, task)
            toks, lps, c = ar.sample_group(model, prompt, G, temperature=T, max_new=ar.MAX_NEW[task.family], seed=k)
            answers = [ar.answer_text(task.family, model.decode(t)) for t in toks]
            rs = [1.0 if ver(task, a)["ok"] else 0.0 for a in answers]
            stats["groups"] += 1; stats["samples"] += G; stats["succ"] += sum(rs)
            stats["informative"] += int(len(set(rs)) > 1)
            stats["unique"].append(len(set(answers)))
            stats["tokens"] += c["computed_tokens"]; stats["seconds"] += c["seconds"]
            f = stats["by_family"].setdefault(task.family, {"groups": 0, "informative": 0, "succ": 0, "samples": 0})
            f["groups"] += 1; f["informative"] += int(len(set(rs)) > 1); f["succ"] += sum(rs); f["samples"] += G
        stats["informative_group_rate"] = stats["informative"] / stats["groups"]
        stats["success_rate"] = stats["succ"] / stats["samples"]
        stats["mean_unique_answers"] = statistics.mean(stats.pop("unique"))
        stats["sample_seconds_per_group"] = stats["seconds"] / stats["groups"]
        rows.append(stats)
        print(json.dumps({k: v for k, v in stats.items() if k != "by_family"}), flush=True)
    frozen = {s: ar.evaluate(model, ver, suite[s]) for s in ("dev", "test")}
    for s in frozen:
        print(s, frozen[s]["ok"], frozen[s]["n"], frozen[s]["by_family"], flush=True)
    # majority / position baseline on repair tasks
    maj = {}
    for s in ("dev", "test"):
        reps = [t for t in suite[s] if t.family.startswith("repair")]
        maj[s] = {L: sum(t.correct == L for t in reps) for L in "ABCD"}
    save("agent_pilot.json", {"pilot": rows, "frozen_eval": frozen, "position_baseline": maj,
                              "verifier": {"calls": ver.calls, "hits": ver.hits, "seconds": ver.seconds},
                              "peak_rss_mb": rss_mb()})


def parse_kv(argv):
    cfg = {}
    for a in argv:
        k, v = a.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        cfg[k] = v
    return cfg


def train(name, kv):
    seed = int(kv.pop("seed", 0))
    steps = int(kv.pop("steps", 12))
    eval_every = int(kv.pop("eval_every", 4))
    rank = int(kv.pop("rank", 8))
    max_tokens_budget = kv.pop("token_budget", None)
    sft_warm = int(kv.pop("sft_warm", 0))
    smoke = bool(kv.pop("smoke", 0))
    cfg = ar.RecipeConfig(**kv)
    model, layers = load(seed, rank)
    params = lora_parameters(layers)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    ver = ar.Verifier()
    suite = at.build_suite(SUITE_SIZES)
    if smoke:
        suite = {k: v[::8] for k, v in suite.items()}
    rng = random.Random(seed)
    pad = model.tokenizer.pad_token_id
    t_start, cpu0 = time.perf_counter(), cpu_seconds()
    cost = {"sample_tokens": 0, "generated_tokens": 0, "train_tokens": 0, "sample_s": 0.0, "train_s": 0.0,
            "eval_s": 0.0, "groups_sampled": 0, "groups_used": 0, "groups_discarded": 0, "samples": 0}

    t0 = time.perf_counter()
    frozen_path = RESULTS / f"frozen_eval_v2{'_smoke' if smoke else ''}.json"
    if frozen_path.exists():  # the frozen model's greedy eval is deterministic: compute once, reuse
        before = json.load(open(frozen_path))["before"]
    else:
        before = {s: ar.evaluate(model, ver, suite[s]) for s in ("dev", "test")}
        save(frozen_path.name, {"before": before})
    cost["eval_s"] += time.perf_counter() - t0
    curve = [{"step": 0, "dev": before["dev"]["ok"], "dev_n": before["dev"]["n"]}]
    print(name, "before dev", before["dev"]["ok"], "test", before["test"]["ok"], flush=True)
    history = []
    train_tasks = list(suite["train"])

    def one_step(step, method):
        nonlocal train_tasks
        groups, rewards_all, info = [], [], {"informative": 0, "sampled": 0, "succ": 0, "n": 0}
        rng.shuffle(train_tasks)
        queue = list(train_tasks)
        budget = cfg.prompts_per_step * (1 + (cfg.max_resample if cfg.dynamic_sampling else 0))
        tried = 0
        while len(groups) < cfg.prompts_per_step and tried < budget and queue:
            task = queue.pop()
            tried += 1
            # random option rotation per group: no fixed letter is systematically rewarded
            task = at.rotate_options(task, rng.randrange(4))
            prompt = ar.episode_prompt(model, ver, task)
            G = 1 if method == "sft" else cfg.group_size
            if method == "sft":
                answers = [ar.oracle_answer(task)]
                assert ver(task, answers[0])["ok"], "oracle demonstration must verify"
                resp = model.encode(answers[0]) + [model.tokenizer.eos_token_id]
                toks, lps = [resp], None
            else:
                t1 = time.perf_counter()
                toks, lps, c = ar.sample_group(model, prompt, G, temperature=cfg.temperature,
                                               max_new=ar.MAX_NEW[task.family], seed=seed * 100003 + step * 101 + tried,
                                               shared=cfg.shared_prefix)
                cost["sample_s"] += time.perf_counter() - t1
                cost["sample_tokens"] += c["computed_tokens"]; cost["generated_tokens"] += c["generated_tokens"]
                answers = [ar.answer_text(task.family, model.decode(t)) for t in toks]
            cost["groups_sampled"] += 1; cost["samples"] += G
            res = [ver(task, a) for a in answers]
            rs = [ar.reward_of(task, r, a, cfg.shaped_reward) for r, a in zip(res, answers)]
            info["sampled"] += 1; info["succ"] += sum(r["ok"] for r in res); info["n"] += G
            rewards_all.append(rs)
            if method == "grpo":
                adv = group_advantages(rs, scale_by_std=cfg.scale_by_std)
                if adv is None:
                    cost["groups_discarded"] += 1
                    if not cfg.dynamic_sampling:
                        groups.append(None)  # counts against the batch: ordinary GRPO
                    continue
                info["informative"] += 1
                groups.append(GroupData(tuple(prompt), [tuple(t) for t in toks], [tuple([1] * len(t)) for t in toks],
                                        [torch.tensor(l, dtype=torch.float64) for l in lps], adv))
            else:  # sft / rft: NLL on verified successes (advantage 1, ratio 1 => gradient of log p)
                keep = [i for i, r in enumerate(res) if r["ok"]]
                if not keep:
                    cost["groups_discarded"] += 1
                    continue
                if method == "rft":
                    # dedupe identical successes so one answer is not overweighted
                    seen, uniq = set(), []
                    for i in keep:
                        if tuple(toks[i]) not in seen:
                            seen.add(tuple(toks[i])); uniq.append(i)
                    keep = uniq
                info["informative"] += 1
                sel = [toks[i] for i in keep]
                groups.append(GroupData(tuple(prompt), [tuple(t) for t in sel], [tuple([1] * len(t)) for t in sel],
                                        [torch.zeros(len(t), dtype=torch.float64) for t in sel], [1.0] * len(sel)))
        real = [g for g in groups if g is not None]
        cost["groups_used"] += len(real)
        stats = {"step": step, "method": method, "groups_used": len(real), "groups_sampled": info["sampled"],
                 "informative_rate": info["informative"] / max(1, info["sampled"]),
                 "sample_success": info["succ"] / max(1, info["n"]),
                 "mean_reward": statistics.mean([r for rs in rewards_all for r in rs]) if rewards_all else 0.0}
        if not real:
            stats.update({"grad_norm": 0.0, "update_norm": 0.0})
            return stats
        t2 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        before_p = [p.detach().clone() for p in params]
        ntok = sum(g.ntok() for g in real)
        clipped = kl = 0.0
        for g in real:
            if method != "grpo":
                # old logprobs := current logprobs so ratio == 1 (pure log-likelihood gradient)
                with torch.no_grad():
                    lp_now, _ = None, None
                    from cheaprl.training.grpo_hf import packed_logprobs
                    from cheaprl.training.tree_attention import pack_tree
                    b, lay = pack_tree(g.prefix, g.branches(), pad)
                    cur = packed_logprobs(model.model, b, mode="tree", temperature=1.0, layout=lay)
                    g.old_logprobs = [c[:len(r)].double() for c, r in zip(cur, g.responses)]
            if cfg.kl_beta:
                with torch.no_grad():
                    for l in layers:
                        l.set_enabled(False)
                    from cheaprl.training.grpo_hf import packed_logprobs
                    from cheaprl.training.tree_attention import pack_tree
                    b, lay = pack_tree(g.prefix, g.branches(), pad)
                    refl = packed_logprobs(model.model, b, mode="tree", temperature=cfg.temperature, layout=lay)
                    g.ref_logprobs = [c[:len(r)].double() for c, r in zip(refl, g.responses)]
                    for l in layers:
                        l.set_enabled(True)
            temp = cfg.temperature if method == "grpo" else 1.0
            if cfg.train_mode == "independent":
                loss, st = independent_grpo_loss(model.model, [g], clip=cfg.clip, clip_high=cfg.clip_high,
                                                 temperature=temp, ntok_norm=ntok, kl_beta=cfg.kl_beta)
            else:
                loss, st = packed_grpo_loss(model.model, g, mode=cfg.train_mode, clip=cfg.clip,
                                            clip_high=cfg.clip_high, temperature=temp, ntok_norm=ntok,
                                            kl_beta=cfg.kl_beta, pad_id=pad)
            loss.backward()
            clipped += st["clipped"]; kl += st.get("kl_sum", 0.0)
            cost["train_tokens"] += len(g.prefix) + sum(len(r) for r in g.responses)
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
        opt.step()
        model.bump_policy_version()  # any cached prefix KV from older weights is now unreachable
        upd = math.sqrt(sum(float((p.detach() - b).norm() ** 2) for p, b in zip(params, before_p)))
        cost["train_s"] += time.perf_counter() - t2
        stats.update({"grad_norm": round(gn, 5), "update_norm": round(upd, 6), "clip_frac": clipped / max(1, ntok),
                      "kl_to_base": kl / max(1, ntok)})
        return stats

    step = 0
    for _ in range(sft_warm):
        step += 1
        history.append(one_step(step, "sft"))
    for _ in range(steps):
        step += 1
        st = one_step(step, cfg.method)
        history.append(st)
        print(name, json.dumps(st), flush=True)
        if step % eval_every == 0:
            t0 = time.perf_counter()
            d = ar.evaluate(model, ver, suite["dev"])
            cost["eval_s"] += time.perf_counter() - t0
            curve.append({"step": step, "dev": d["ok"], "dev_n": d["n"], "by_family": d["by_family"]})
            print(name, "dev", d["ok"], d["by_family"], flush=True)
        if max_tokens_budget and cost["sample_tokens"] >= max_tokens_budget:
            break
    t0 = time.perf_counter()
    after = {s: ar.evaluate(model, ver, suite[s]) for s in ("dev", "test")}
    train_eval = ar.evaluate(model, ver, suite["train"][::8])
    cost["eval_s"] += time.perf_counter() - t0
    wall, cpu = time.perf_counter() - t_start, cpu_seconds() - cpu0
    out = {"name": name, "seed": seed, "steps": steps, "sft_warm": sft_warm, "rank": rank, "config": cfg.__dict__,
           "before": {s: {k: v for k, v in before[s].items() if k != "rows"} for s in before},
           "after": {s: {k: v for k, v in after[s].items() if k != "rows"} for s in after},
           "train_subset_after": {k: v for k, v in train_eval.items() if k != "rows"},
           "after_rows": after["test"]["rows"], "before_rows": before["test"]["rows"],
           "history": history, "dev_curve": curve, "cost": cost,
           "verifier": {"calls": ver.calls, "hits": ver.hits, "seconds": round(ver.seconds, 2)},
           "wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "peak_rss_mb": rss_mb()}
    save(f"{name}.json", out)
    print(name, "DONE test", before["test"]["ok"], "->", after["test"]["ok"], "/", after["test"]["n"],
          "wall", round(wall), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        pilot(sys.argv[2:])
    else:
        train(sys.argv[2], parse_kv(sys.argv[3:]))
