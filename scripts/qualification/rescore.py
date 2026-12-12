"""Re-verify every saved answer in an eval JSONL with the infra-safe sandbox (retries; raises on infra failure).
Writes <file>.rescored.jsonl and a summary; reports how many verdicts changed."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sandbox  # noqa: E402
import sealed_tasks  # noqa: E402
import train_tasks  # noqa: E402
from eval_tasks import pass_at_k  # noqa: E402

for fn in sys.argv[1:]:
    p = Path(fn)
    split = "sealed" if "_sealed_" in p.name else "dev"
    T = {t["id"]: t for t in (sealed_tasks.T if split == "sealed" else train_tasks.build(split))}
    rows = [json.loads(l) for l in open(p)]
    changed = []
    for r in rows:
        v = sandbox.run({"answer.txt": r["answer"], "test.py": T[r["id"]]["test"]}, ["python3", "-I", "test.py"], timeout=10)
        ok = v["rc"] == 0
        if ok != r["ok"]:
            changed.append((r["id"], r["ok"], ok))
        r["ok_original"], r["ok"], r["msg"] = r["ok"], ok, v["stdout"].strip()[-160:]
    with open(p.with_suffix(".rescored.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    by = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r["ok"])
    fam = {}
    for r in rows:
        fam.setdefault(r["family"], []).append(r["ok"])
    k = max(len(v) for v in by.values())
    s = {"file": p.name, "n_tasks": len(by), "pass@1": sum(pass_at_k(len(v), sum(v), 1) for v in by.values()) / len(by),
         f"pass@{k}": sum(pass_at_k(len(v), sum(v), k) for v in by.values()) / len(by),
         "solved": sorted(i for i, v in by.items() if any(v)), "by_family": {f: f"{sum(v)}/{len(v)}" for f, v in fam.items()},
         "verdicts_changed_by_rescore": changed, "truncated_frac": sum(r["truncated"] for r in rows) / len(rows)}
    p.with_suffix(".rescored.summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s))
