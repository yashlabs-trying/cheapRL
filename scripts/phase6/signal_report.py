"""Learning-signal diagnostics from a k-sample evaluation (results/phase6/eval/<tag>/rows.jsonl).

For each task: c successes out of k samples, p = c/k. The probability that a GRPO group of size G has non-zero
reward variance (a "useful" group) is 1 - p^G - (1-p)^G. Reports per category / level / template and the
difficulty window (tasks with 0 < p < 1).

  python scripts/phase6/signal_report.py TAG [--G 4]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def useful(p, G):
    return 1 - p ** G - (1 - p) ** G


def main(tag, G=4):
    rows = [json.loads(l) for l in (ROOT / "results" / "phase6" / "eval" / tag / "rows.jsonl").open()]
    per = []
    for r in rows:
        k = len(r["samples"])
        c = sum(s["reward"] for s in r["samples"])
        per.append({"id": r["id"], "category": r["category"], "level": r["level"], "template": r["template"],
                    "k": k, "c": c, "p": c / k, "invalid": sum(not s["valid"] for s in r["samples"]) / k,
                    "trunc": sum(s["truncated"] for s in r["samples"]) / k})
    out = {"tag": tag, "tasks": len(per), "G": G,
           "mean_p": sum(x["p"] for x in per) / len(per),
           "tasks_any_success": sum(x["c"] > 0 for x in per),
           "tasks_all_success": sum(x["c"] == x["k"] for x in per),
           "difficulty_window_tasks": sum(0 < x["p"] < 1 for x in per),
           "expected_useful_group_rate": sum(useful(x["p"], G) for x in per) / len(per),
           "invalid_rate": sum(x["invalid"] for x in per) / len(per),
           "truncation_rate": sum(x["trunc"] for x in per) / len(per)}
    for key in ("category", "level", "template"):
        g = defaultdict(list)
        for x in per:
            g[str(x[key])].append(x)
        out["by_" + key] = {kk: {"n": len(v), "mean_p": round(sum(x["p"] for x in v) / len(v), 3),
                                 "any": sum(x["c"] > 0 for x in v),
                                 "useful": round(sum(useful(x["p"], G) for x in v) / len(v), 3),
                                 "invalid": round(sum(x["invalid"] for x in v) / len(v), 3)}
                            for kk, v in sorted(g.items())}
    out["per_task"] = per
    path = ROOT / "results" / "phase6" / "eval" / tag / "signal.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_task", "by_template")}, indent=1))
    print(json.dumps(out["by_template"], indent=0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[sys.argv.index("--G") + 1]) if "--G" in sys.argv else 4)
