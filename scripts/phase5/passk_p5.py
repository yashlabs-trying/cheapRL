"""Learning-signal diagnostic (Phase 5.8): base-model pass@k and the probability that a GRPO group is useful.
n=8 samples per task at T=1.0 (the training temperature), raw decoding, sandboxed verification.
Unbiased pass@k = 1 - C(n-c, k) / C(n, k).  P(useful group of size G) = 1 - [C(c, G) + C(n-c, G)] / C(n, G),
i.e. the chance that G samples drawn without replacement are not all equal.
Usage: python scripts/phase5/passk_p5.py --split dev|train [--n_tasks 20] [--tag base] [--adapter state.pt]
Raw: results/phase5/passk_{split}_{tag}.json (resumable: finished tasks are kept)"""
from __future__ import annotations
import argparse, json, os, sys, time
from math import comb
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "qualification")); sys.path.insert(0, str(Path(__file__).parent))
from cheaprl.environments.sandbox import Sandbox  # noqa: E402
from cheaprl.inference.model import LocalModel  # noqa: E402
from cheaprl.training.trainer import Verifier, evaluate  # noqa: E402
import train_tasks  # noqa: E402
from eval_tasks import REV, SYSTEM  # noqa: E402
from e2e_p5 import to_task  # noqa: E402


def pass_at(n, c, k):
    return 1.0 - (comb(n - c, k) / comb(n, k) if n - c >= k else 0.0)


def useful(n, c, G):
    return 1.0 - (comb(c, G) + comb(n - c, G)) / comb(n, G)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev"); ap.add_argument("--n_tasks", type=int, default=20)
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--tag", default="base"); ap.add_argument("--adapter", default=None); ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    out = ROOT / "results" / "phase5" / f"passk_{a.split}_{a.tag}.json"
    R = json.loads(out.read_text()) if out.exists() else {"rows": []}
    done = {r["id"] for r in R["rows"]}
    tasks = [to_task(t) for t in train_tasks.build(a.split)][:a.n_tasks]
    todo = [t for t in tasks if t.id not in done]
    m = LocalModel(revision=REV)
    if a.adapter:
        from cheaprl.training.lora import inject_lora
        layers = inject_lora(m.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=8, alpha=16)
        sd = torch.load(a.adapter, weights_only=False)
        with torch.no_grad():
            for p, v in zip([p for l in layers for p in (l.A, l.B)], sd["lora"]):
                p.copy_(v)
    sb = Sandbox(); sb.verify(); ver = Verifier(sb)
    t0 = time.time()
    for b in range(0, len(todo), a.batch):
        r = evaluate(m, todo[b:b + a.batch], ver, system=SYSTEM, k=a.n, temperature=1.0, max_new=a.max_new,
                     batch=a.batch, seed=1234 + b)
        for row in r["rows"]:
            row.pop("answers")
            R["rows"].append(row)
        out.write_text(json.dumps(R, indent=1))
        print(f"{len(R['rows'])}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    rows = R["rows"]
    n = a.n
    R["summary"] = {"tasks": len(rows), "n": n, "max_new": a.max_new, "temperature": 1.0,
                    **{f"pass@{k}": sum(pass_at(n, r["correct"], k) for r in rows) / len(rows) for k in (1, 2, 4, 8) if k <= n},
                    **{f"useful_group_prob_G{G}": sum(useful(n, r["correct"], G) for r in rows) / len(rows) for G in (4, 8) if G <= n},
                    "tasks_never_solved": sum(r["correct"] == 0 for r in rows),
                    "tasks_always_solved": sum(r["correct"] == n for r in rows),
                    "by_family": {f: f"{sum(r['correct'] for r in rows if r['family'] == f)}/{n * sum(r['family'] == f for r in rows)}"
                                  for f in sorted({r["family"] for r in rows})},
                    "seconds_this_session": round(time.time() - t0, 1)}
    out.write_text(json.dumps(R, indent=1))
    print(json.dumps(R["summary"], indent=1))


if __name__ == "__main__":
    main()
