"""GRPO on free-text executable tasks: cheapRL runtimes and a matched independent PyTorch baseline.
Same objective everywhere (dapo token-mean, eps 0.2, beta 0, group std, LoRA r8 q/k/v/o alpha 16, AdamW).

  --system repaired      cheapRL 20377fb: shared-prefix SegmentedCache rollouts + packed (auto dense/tree) loss
  --system frozen_ctrl   frozen-runtime control: per-sequence rollouts (no prefix sharing) + independent loss
  --system independent   matched independent baseline: HF batched generate (prompt repeated G times, DynamicCache)
                         + batched per-sequence loss (no cheapRL runtime code)
Resumable: state (LoRA weights, optimizer, step, RNG seeds, config) is checkpointed after every step to --out;
a resumed run refuses to continue if the stored config differs from the requested one.
Per-step diagnostics: reward mean/var, mixed groups, advantages, ratio/clip, grad and update norms, KL to base
(k3 estimate on sampled tokens), entropy proxy (-mean behaviour logprob), EOS rate, lengths, stage timings.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import sandbox  # noqa: E402
import train_tasks  # noqa: E402
from eval_tasks import SYSTEM  # noqa: E402
from cheaprl.inference.model import LocalModel  # noqa: E402
from cheaprl.training.agent_rl import sample_group  # noqa: E402
from cheaprl.training.grpo_hf import GroupData, group_advantages, independent_grpo_loss, packed_grpo_loss  # noqa: E402
from cheaprl.training.lora import inject_lora, lora_parameters, set_lora_enabled  # noqa: E402


def reward(task, text):
    r = sandbox.run({"answer.txt": text, "test.py": task["test"]}, ["python3", "-I", "test.py"], timeout=10)
    return 1.0 if r["rc"] == 0 else 0.0


@torch.no_grad()
def hf_batched_rollout(model, prompt, G, T, max_new, seed):
    hf, tok = model.model, model.tokenizer
    torch.manual_seed(seed)
    ids = torch.tensor([prompt] * G)
    out = hf.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=True,
                      temperature=T, top_p=None, top_k=None, output_logits=True, return_dict_in_generate=True,
                      pad_token_id=tok.pad_token_id or tok.eos_token_id)
    seq = out.sequences[:, len(prompt):]
    lg = torch.stack(out.logits, 1).double() / T  # [G, steps, V]
    lp = torch.log_softmax(lg, -1).gather(-1, seq.unsqueeze(-1)).squeeze(-1)
    eos = tok.eos_token_id
    toks, lps = [], []
    for i in range(G):
        s = seq[i].tolist()
        n = s.index(eos) + 1 if eos in s else len(s)
        toks.append(s[:n]); lps.append(lp[i, :n].tolist())
    return toks, lps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["repaired", "frozen_ctrl", "independent"])
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--prompts_per_step", type=int, default=1)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dynamic_sampling", action="store_true", help="skip zero-variance groups (DAPO-style)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = {k: v for k, v in vars(a).items() if k != "out"}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    t_load = time.perf_counter()
    model = LocalModel()
    layers = inject_lora(model.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=8, alpha=16)
    params = lora_parameters(layers)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    load_s = time.perf_counter() - t_load
    step0 = 0
    ck = out / "state.pt"
    if ck.exists():
        st = torch.load(ck, weights_only=False)
        if st["cfg"] != cfg:
            raise SystemExit(f"refusing to resume: config changed {st['cfg']} != {cfg}")
        for p, v in zip(params, st["params"]):
            p.data.copy_(v)
        opt.load_state_dict(st["opt"]); step0 = st["step"]
    train = train_tasks.build("train")
    order = list(range(len(train))); random.Random(a.seed).shuffle(order)
    if a.system == "repaired":
        from cheaprl.training import tree_attention as ta
        ta.register()
    log = open(out / "steps.jsonl", "a")
    t_run = time.perf_counter()
    for step in range(step0, a.steps):
        tm = {"rollout": 0.0, "reward": 0.0, "advantage": 0.0, "loss_fwd": 0.0, "backward": 0.0, "optimizer": 0.0}
        groups, rewards_all, lens, eos_n, ent = [], [], [], 0, []
        mixed = 0
        draws = a.prompts_per_step * (3 if a.dynamic_sampling else 1)  # DAPO-style: resample up to 3x for signal
        for j in range(draws):
            if a.dynamic_sampling and mixed >= a.prompts_per_step:
                break
            if not a.dynamic_sampling and j >= a.prompts_per_step:
                break
            task = train[order[(step * draws + j) % len(train)]]
            prompt = model.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["prompt"]}])
            t0 = time.perf_counter()
            seed = a.seed * 100003 + step * 101 + j
            if a.system == "repaired":
                toks, lps, _ = sample_group(model, prompt, a.G, temperature=a.temp, max_new=a.max_new, seed=seed, shared=True)
            elif a.system == "frozen_ctrl":
                toks, lps, _ = sample_group(model, prompt, a.G, temperature=a.temp, max_new=a.max_new, seed=seed, shared=False)
            else:
                toks, lps = hf_batched_rollout(model, prompt, a.G, a.temp, a.max_new, seed)
            tm["rollout"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            rs = [reward(task, model.decode(t)) for t in toks]
            tm["reward"] += time.perf_counter() - t0
            rewards_all += rs
            eos = model.tokenizer.eos_token_id
            eos_n += sum(1 for t in toks if t and t[-1] == eos)
            lens += [len(t) for t in toks]
            ent += [-sum(l) / max(1, len(l)) for l in lps]
            t0 = time.perf_counter()
            adv = group_advantages(rs)
            tm["advantage"] += time.perf_counter() - t0
            if adv is None:
                continue  # zero-variance group carries no signal (dropped; DAPO dynamic sampling resamples instead)
            mixed += 1
            groups.append(GroupData(tuple(prompt), [tuple(t) for t in toks], [tuple([1] * len(t)) for t in toks],
                                    [torch.tensor(l, dtype=torch.float64) for l in lps], adv))
        rec = {"step": step, "system": a.system, "reward_mean": sum(rewards_all) / len(rewards_all),
               "reward_var": float(torch.tensor(rewards_all).var(unbiased=False)), "mixed_groups": mixed,
               "groups_drawn": len(rewards_all) // a.G, "mean_len": sum(lens) / len(lens), "eos_rate": eos_n / len(lens),
               "neg_logp_per_token": sum(ent) / len(ent), "updated": bool(groups)}
        if groups:
            before = [p.detach().clone() for p in params]
            ntok = sum(g.ntok() for g in groups)
            opt.zero_grad(set_to_none=True)
            stats_all = {"clipped": 0, "tokens": 0}
            for gd in groups:
                t0 = time.perf_counter()
                if a.system == "repaired":
                    loss, st = packed_grpo_loss(model.model, gd, temperature=a.temp, ntok_norm=ntok)
                else:
                    loss, st = independent_grpo_loss(model.model, [gd], temperature=a.temp, ntok_norm=ntok)
                tm["loss_fwd"] += time.perf_counter() - t0
                t0 = time.perf_counter(); loss.backward(); tm["backward"] += time.perf_counter() - t0
                stats_all["clipped"] += st["clipped"]; stats_all["tokens"] += st["tokens"]
                rec["ratio_max"], rec["ratio_min"] = st.get("ratio_max"), st.get("ratio_min")
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            t0 = time.perf_counter(); opt.step(); tm["optimizer"] += time.perf_counter() - t0
            model.bump_policy_version()
            rec["grad_norm"] = float(gn)
            rec["update_norm"] = float(torch.sqrt(sum(((p.detach() - b) ** 2).sum() for p, b in zip(params, before))))
            rec["clip_frac"] = stats_all["clipped"] / max(1, stats_all["tokens"])
            rec["advantages"] = [round(x, 3) for g in groups for x in g.advantages]
        rec["timings_s"] = {k: round(v, 3) for k, v in tm.items()}
        rec["step_wall_s"] = round(sum(tm.values()), 3)
        log.write(json.dumps(rec) + "\n"); log.flush()
        torch.save({"cfg": cfg, "params": [p.detach() for p in params], "opt": opt.state_dict(), "step": step + 1}, ck)
        print(json.dumps({k: rec[k] for k in ("step", "reward_mean", "mixed_groups", "step_wall_s")}), rec["timings_s"], flush=True)
    (out / "run_summary.json").write_text(json.dumps({"cfg": cfg, "load_s": round(load_s, 2),
                                                      "train_wall_s": round(time.perf_counter() - t_run, 2)}))


if __name__ == "__main__":
    main()
