"""Greedy pass@1 evaluation (raw decoding, sandboxed verification) of the base model or a trained LoRA state.
Splits: dev (20 procedural dev tasks), sealed (Phase 4 historical sealed set), blind (Phase 5 blind set: evaluate
ONLY at the predeclared checkpoints -- base and the single final selected checkpoint).
Abstention tasks are reported separately from task success.
Usage: python scripts/phase5/eval_p5.py --split dev --tag base [--adapter results/.../state.pt]
Raw: results/phase5/eval_{split}_{tag}.json"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "qualification")); sys.path.insert(0, str(Path(__file__).parent))
from cheaprl.environments.sandbox import Sandbox  # noqa: E402
from cheaprl.inference.model import LocalModel  # noqa: E402
from cheaprl.training.trainer import Task, Verifier, evaluate  # noqa: E402
from eval_tasks import REV, SYSTEM  # noqa: E402


def load_tasks(split):
    if split == "dev":
        import train_tasks
        raw = train_tasks.build("dev")
    elif split == "sealed":
        import sealed_tasks
        raw = sealed_tasks.T
    elif split == "blind":
        import blind_tasks
        raw = blind_tasks.T
    else:
        raise SystemExit(split)
    return raw, [Task(id=t["id"], prompt=t["prompt"], files={"test.py": t["test"]}, family=t["family"]) for t in raw]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default=None); ap.add_argument("--max_new", type=int, default=384)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    raw, tasks = load_tasks(a.split)
    m = LocalModel(revision=REV)
    if a.adapter:
        from cheaprl.training.lora import inject_lora
        layers = inject_lora(m.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=8, alpha=16)
        sd = torch.load(a.adapter, weights_only=True)
        with torch.no_grad():
            for p, v in zip([p for l in layers for p in (l.A, l.B)], sd["lora"]):
                p.copy_(v)
    sb = Sandbox(); sb.verify()
    t0 = time.time()
    r = evaluate(m, tasks, Verifier(sb), system=SYSTEM, k=1, temperature=0.0, max_new=a.max_new, batch=8)
    abst = {t["id"] for t in raw if t.get("abstain")}
    rows = r["rows"]
    task_rows = [x for x in rows if x["id"] not in abst]
    out = {"split": a.split, "tag": a.tag, "adapter": a.adapter, "max_new": a.max_new, "decoding": "greedy, raw",
           "pass@1": sum(x["correct"] for x in task_rows) / len(task_rows), "n_tasks": len(task_rows),
           "abstention_correct": {x["id"]: bool(x["correct"]) for x in rows if x["id"] in abst},
           "by_family": {f: f"{sum(x['correct'] for x in task_rows if x['family'] == f)}/{sum(x['family'] == f for x in task_rows)}"
                         for f in sorted({x["family"] for x in task_rows})},
           "solved": [x["id"] for x in task_rows if x["correct"]], "seconds": round(time.time() - t0, 1), "rows": rows}
    (ROOT / "results" / "phase5" / f"eval_{a.split}_{a.tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
