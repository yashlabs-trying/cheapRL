"""Evaluate a policy on sealed / dev free-text tasks: generate with HF (batched, left padding), verify every answer
in the WSL bubblewrap sandbox. Resumable: completed (task, sample) pairs in the output JSONL are skipped.

  python eval_tasks.py --split sealed --k 1                 # greedy pass@1
  python eval_tasks.py --split sealed --k 4 --temp 0.8      # sampled pass@k (unbiased estimator)
  python eval_tasks.py --split dev --adapter path/to/lora   # trained policy
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import sandbox  # noqa: E402
import sealed_tasks  # noqa: E402
import train_tasks  # noqa: E402

ROOT = HERE.parents[1]
REV = "7ae557604adf67be50417f59c2c2f167def9a775"
SYSTEM = "You are a careful software engineer. Answer exactly in the requested format."


def tasks(split):
    return sealed_tasks.T if split == "sealed" else train_tasks.build(split)


def verify(task, answer):
    r = sandbox.run({"answer.txt": answer, "test.py": task["test"]}, ["python3", "-I", "test.py"], timeout=10)
    return r["rc"] == 0, r["stdout"].strip()[-160:]


def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="sealed")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max_new", type=int, default=320)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=REV, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).eval()
    out_p = ROOT / "results" / "qualification" / f"eval_{a.split}_{a.tag}_k{a.k}_t{a.temp}.jsonl"
    done = set()
    if out_p.exists():
        for l in open(out_p):
            r = json.loads(l); done.add((r["id"], r["sample"]))
    ts = tasks(a.split)
    jobs = [(t, s) for t in ts for s in range(a.k) if (t["id"], s) not in done]
    t0 = time.time()
    gen_s = ver_s = 0.0
    for i in range(0, len(jobs), a.batch):
        chunk = jobs[i:i + a.batch]
        texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["prompt"]}],
                                         tokenize=False, add_generation_prompt=True) for t, _ in chunk]
        enc = tok(texts, return_tensors="pt", padding=True)
        torch.manual_seed(a.seed * 100003 + i)
        tg = time.time()
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=a.max_new, do_sample=a.temp > 0,
                               temperature=a.temp if a.temp > 0 else None, top_p=None, top_k=None,
                               pad_token_id=tok.pad_token_id)
        gen_s += time.time() - tg
        new = g[:, enc["input_ids"].shape[1]:]
        with open(out_p, "a") as f:
            for (t, s), ids in zip(chunk, new):
                ans = tok.decode(ids, skip_special_tokens=True)
                ntok = int((ids != tok.pad_token_id).sum())
                tv = time.time(); ok, msg = verify(t, ans); ver_s += time.time() - tv
                f.write(json.dumps({"id": t["id"], "family": t["family"], "sample": s, "ok": ok, "tokens": ntok,
                                    "truncated": ntok >= a.max_new, "msg": msg, "answer": ans}) + "\n")
        print(f"{min(i + a.batch, len(jobs))}/{len(jobs)} {time.time() - t0:.0f}s gen {gen_s:.0f}s verify {ver_s:.0f}s", flush=True)
    rows = [json.loads(l) for l in open(out_p)]
    by = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r["ok"])
    summ = {"split": a.split, "tag": a.tag, "k": a.k, "temp": a.temp, "n_tasks": len(by),
            "pass@1": sum(pass_at_k(len(v), sum(v), 1) for v in by.values()) / len(by),
            f"pass@{a.k}": sum(pass_at_k(len(v), sum(v), a.k) for v in by.values()) / len(by),
            "solved": sorted(k for k, v in by.items() if any(v)),
            "by_family": {}, "truncated_frac": sum(r["truncated"] for r in rows) / len(rows),
            "mean_tokens": sum(r["tokens"] for r in rows) / len(rows), "gen_s": round(gen_s, 1), "verify_s": round(ver_s, 1)}
    fam = {}
    for r in rows:
        fam.setdefault(r["family"], []).append(r["ok"])
    summ["by_family"] = {k: f"{sum(v)}/{len(v)}" for k, v in fam.items()}
    (out_p.with_suffix(".summary.json")).write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
