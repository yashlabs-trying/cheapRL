"""Evaluate a model on a Phase 6 split with the one-shot agent harness (identical for every model).

  python scripts/phase6/evaluate.py --split dev --tag base_coder [--adapter PATH] [--k 1 --temperature 0]
        [--limit N] [--ids a,b] [--max_new 384] [--backend local|deepseek]

Greedy (k=1, T=0) gives pass@1; k>1 at T>0 gives the unbiased pass@k for every k' <= k. Resumable: per-task rows are
appended to results/phase6/eval/<tag>/rows.jsonl and skipped on restart. Summary in summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench import load  # noqa: E402
from env import SYSTEM, Env, extract_script  # noqa: E402

ROOT = HERE.parents[1]
MODELS = {"coder05": ("Qwen/Qwen2.5-Coder-0.5B-Instruct", "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"),
          "qwen05": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")}


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def load_local(model_key, adapter=None, rank=8):
    import torch
    sys.path.insert(0, str(ROOT))
    from cheaprl.inference.model import LocalModel
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    name, rev = MODELS[model_key]
    m = LocalModel(name, revision=rev)
    if adapter:
        from cheaprl.training.lora import inject_lora, lora_parameters
        layers = inject_lora(m.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=rank, alpha=2 * rank)
        sd = torch.load(adapter, weights_only=True)
        params = lora_parameters(layers)
        assert len(params) == len(sd["lora"]), "adapter layout mismatch"
        with torch.no_grad():
            for p, v in zip(params, sd["lora"]):
                p.copy_(v)
    return m


def generate_local(m, tasks, k, temperature, max_new, seed):
    from cheaprl.inference.rollout import sample_groups
    from cheaprl.training.trainer import chat_prompt
    prompts = [chat_prompt(m, SYSTEM, t.prompt) for t in tasks]
    r = sample_groups(m, prompts, k, temperature=temperature, max_new=max_new, seed=seed)
    eos = m.tokenizer.eos_token_id
    outs = []
    for toks in r.tokens:
        outs.append({"text": m.decode(toks), "gen_tokens": len(toks),
                     "truncated": len(toks) >= max_new and (not toks or toks[-1] != eos)})
    return outs, r.seconds, [len(p) for p in prompts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="coder05"); ap.add_argument("--adapter", default=None)
    ap.add_argument("--backend", default="local"); ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0); ap.add_argument("--max_new", type=int, default=384)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--ids", default="")
    ap.add_argument("--batch", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = ROOT / "results" / "phase6" / "eval" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    tasks = load(a.split)
    if a.ids:
        want = set(a.ids.split(","))
        tasks = [t for t in tasks if t.id in want]
    if a.limit:
        tasks = tasks[:a.limit]
    rows_path = out / "rows.jsonl"
    done = {json.loads(l)["id"] for l in rows_path.open()} if rows_path.exists() else set()
    todo = [t for t in tasks if t.id not in done]
    cfg = vars(a)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    env = Env()
    proc = psutil.Process()
    m = load_local(a.model, a.adapter) if a.backend == "local" and todo else None
    if a.backend == "deepseek" and todo:
        import deepseek_client
        client = deepseek_client.Client()
    bs = max(1, a.batch // max(1, a.k)) if a.k > 1 else a.batch
    for b in range(0, len(todo), bs):
        chunk = todo[b:b + bs]
        t0, c0 = time.perf_counter(), time.process_time()
        if a.backend == "local":
            outs, gen_s, plens = generate_local(m, chunk, a.k, a.temperature, a.max_new, a.seed + b)
        else:
            outs, gen_s, plens = client.generate([t.prompt for t in chunk], SYSTEM, a.k, a.temperature, a.max_new)
        scripts = [extract_script(o["text"]) for o in outs]
        flat_tasks = [t for t in chunk for _ in range(a.k)]
        runnable = [i for i, s in enumerate(scripts) if s is not None]
        tv = time.perf_counter()
        res = env.run_scripts([flat_tasks[i] for i in runnable], [scripts[i] for i in runnable]) if runnable else []
        verify_s = time.perf_counter() - tv
        by_i = dict(zip(runnable, res))
        with rows_path.open("a") as f:
            for j, t in enumerate(chunk):
                samples = []
                for s in range(a.k):
                    i = j * a.k + s
                    r = by_i.get(i, {"reward": 0.0, "detail": "invalid: no bash code block", "output": ""})
                    samples.append({"text": outs[i]["text"], "valid": scripts[i] is not None, "reward": r["reward"],
                                    "detail": r["detail"], "exec_output": r["output"][-1500:],
                                    "gen_tokens": outs[i]["gen_tokens"], "truncated": outs[i]["truncated"],
                                    "cost_usd": outs[i].get("cost_usd", 0.0)})
                f.write(json.dumps({"id": t.id, "category": t.category, "level": t.level, "template": t.template,
                                    "prompt_tokens": plens[j] if j < len(plens) else None, "samples": samples,
                                    "batch_gen_s": gen_s / len(chunk), "batch_verify_s": verify_s / len(chunk),
                                    "batch_wall_s": (time.perf_counter() - t0) / len(chunk),
                                    "batch_cpu_s": (time.process_time() - c0) / len(chunk)}) + "\n")
        print(f"{a.tag}: {b + len(chunk)}/{len(todo)} done", flush=True)
    rows = [json.loads(l) for l in rows_path.open()]
    rows = [r for r in rows if r["id"] in {t.id for t in tasks}]
    summary(rows, a, out, proc)


def summary(rows, a, out, proc):
    k = a.k
    s = {"tag": a.tag, "split": a.split, "model": a.model, "adapter": a.adapter, "backend": a.backend, "k": k,
         "temperature": a.temperature, "max_new": a.max_new, "tasks": len(rows)}
    n_succ = [sum(x["reward"] for x in r["samples"]) for r in rows]
    for kk in sorted({1, 2, 4, 8, k} & set(range(1, k + 1))):
        s[f"pass@{kk}"] = sum(pass_at_k(k, int(c), kk) for c in n_succ) / max(1, len(rows))
    s["solved_tasks"] = sum(c > 0 for c in n_succ)
    samples = [x for r in rows for x in r["samples"]]
    s["invalid_rate"] = sum(not x["valid"] for x in samples) / max(1, len(samples))
    s["truncated_rate"] = sum(x["truncated"] for x in samples) / max(1, len(samples))
    s["mean_gen_tokens"] = sum(x["gen_tokens"] for x in samples) / max(1, len(samples))
    succ = sum(x["reward"] for x in samples)
    s["gen_tokens_per_success"] = sum(x["gen_tokens"] for x in samples) / succ if succ else None
    s["wall_s_per_success"] = sum(r["batch_wall_s"] for r in rows) / sum(n_succ) if sum(n_succ) else None
    s["wall_s_total"] = sum(r["batch_wall_s"] for r in rows)
    s["cpu_s_total"] = sum(r["batch_cpu_s"] for r in rows)
    s["cost_usd_total"] = sum(x.get("cost_usd", 0.0) for x in samples)
    mi = proc.memory_info()
    s["peak_rss_mb_this_process"] = getattr(mi, "peak_wset", mi.rss) >> 20
    for key, f in (("by_category", "category"), ("by_level", "level"), ("by_template", "template")):
        g = {}
        for r, c in zip(rows, n_succ):
            g.setdefault(str(r[f]), []).append(pass_at_k(k, int(c), 1))
        s[key] = {kk: f"{sum(v):.2f}/{len(v)}" for kk, v in sorted(g.items())}
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({kk: v for kk, v in s.items() if kk != "by_template"}, indent=1))


if __name__ == "__main__":
    main()
