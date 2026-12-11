"""Interleaved fair comparison: every task runs through every mode back-to-back.

Mode order is rotated per task so no mode always runs first (cold) or last
(warm). Results include per-task ratios and a crossover split by how expensive
the independent run was.
"""

import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cheaprl.benchmarks.runner import BenchEngine, summarize
from cheaprl.benchmarks.tasks import build_tasks

MODES = ["independent", "env", "tests", "cache", "full"]


def stratified(n=40):
    tasks = build_tasks()
    by = {}
    for t in tasks:
        by.setdefault(t.category, []).append(t)
    out = []
    per = n // len(by)
    for cat in sorted(by):
        out += by[cat][:per]
    return out


def main(n=40, root_dir="results/interleaved_store"):
    tasks = stratified(n)
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)
    engines = {m: BenchEngine(root / m) for m in MODES}
    rows = []
    t0 = time.time()
    for i, spec in enumerate(tasks):
        order = MODES[i % len(MODES):] + MODES[:i % len(MODES)]
        rec = {"task": spec.id, "category": spec.category, "param": spec.param, "modes": {}}
        for m in order:
            r = engines[m].run_task(spec, m).as_dict()
            rec["modes"][m] = {"wall_s": r["wall_s"], "subprocesses": r["subprocesses"],
                               "ok": r["ok"], "cache": r["cache_stats"],
                               "create_ms": r["branch_create_ms"]}
        rows.append(rec)
        if (i + 1) % 5 == 0:
            print(f"{i + 1}/{len(tasks)}", flush=True)
    for e in engines.values():
        e.close()
    summary = {}
    for m in MODES:
        walls = [r["modes"][m]["wall_s"] for r in rows]
        summary[m] = {
            "tasks": len(rows), "correct": sum(r["modes"][m]["ok"] for r in rows),
            "wall_sum_s": round(sum(walls), 3), "wall_mean_s": round(statistics.mean(walls), 3),
            "subprocesses": sum(r["modes"][m]["subprocesses"] for r in rows),
        }
    ratios = {}
    for m in MODES:
        if m == "independent":
            continue
        rs = [r["modes"]["independent"]["wall_s"] / max(r["modes"][m]["wall_s"], 1e-9) for r in rows]
        ratios[m] = {"mean_speedup_vs_independent": round(statistics.mean(rs), 3),
                     "median_speedup": round(statistics.median(rs), 3),
                     "wins": sum(1 for x in rs if x > 1.0),
                     "losses": sum(1 for x in rs if x <= 1.0),
                     "p10": round(sorted(rs)[int(0.1 * (len(rs) - 1))], 3),
                     "p90": round(sorted(rs)[int(0.9 * (len(rs) - 1))], 3)}
    # crossover: sort tasks by independent wall time, compare the cheapest and
    # most expensive thirds
    ordered = sorted(rows, key=lambda r: r["modes"]["independent"]["wall_s"])
    third = max(1, len(ordered) // 3)
    crossover = {}
    for label, part in (("cheap_third", ordered[:third]), ("expensive_third", ordered[-third:])):
        crossover[label] = {}
        for m in MODES:
            if m == "independent":
                continue
            rs = [r["modes"]["independent"]["wall_s"] / max(r["modes"][m]["wall_s"], 1e-9) for r in part]
            crossover[label][m] = round(statistics.mean(rs), 3)
    out = {"mode_order_rotated": True, "summary": summary, "ratios": ratios,
           "crossover": crossover, "rows": rows, "elapsed_s": round(time.time() - t0, 1)}
    Path("results").mkdir(exist_ok=True)
    Path("results/interleaved.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("summary", "ratios", "crossover", "elapsed_s")}, indent=1))
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
