"""Fair interleaved engine benchmark on all 100 tasks: independent vs frozen cache vs repaired cache.

Mode order rotates per task. Conditions:
  independent : fresh workspace + subprocess per check (no reuse)
  cache       : frozen 90fd51a engine (durable store, build step, double run on miss)
  cache_r     : repaired engine (non-durable digest-verified store, no redundant build,
                one execution per miss, cost-aware admission)
  full_r      : repaired + trajectory tree accounting
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

from common import RESULTS, save
from cheaprl.benchmarks.runner import BenchEngine
from cheaprl.benchmarks.tasks import build_tasks

MODES = {"independent": ("independent", False), "cache": ("cache", False),
         "cache_r": ("cache", True), "full_r": ("full", True)}


def main(n=100):
    tasks = build_tasks()[:n]
    root = Path(RESULTS / "interleaved_store")
    names = list(MODES)
    engines = {m: BenchEngine(root / m, repaired=MODES[m][1]) for m in names}
    rows = []
    t0 = time.time()
    for i, spec in enumerate(tasks):
        order = names[i % len(names):] + names[:i % len(names)]
        rec = {"task": spec.id, "category": spec.category, "modes": {}}
        for m in order:
            r = engines[m].run_task(spec, MODES[m][0]).as_dict()
            rec["modes"][m] = {"wall_s": r["wall_s"], "subprocesses": r["subprocesses"], "ok": r["ok"],
                               "cache": r["cache_stats"],
                               "invalid": [b for b in r["branches"] if b["ok"] != b["expected_ok"]]}
        rows.append(rec)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    for e in engines.values():
        e.close()
    summary, ratios, cross = {}, {}, {}
    for m in names:
        summary[m] = {"tasks": len(rows), "correct": sum(r["modes"][m]["ok"] for r in rows),
                      "wall_sum_s": round(sum(r["modes"][m]["wall_s"] for r in rows), 2),
                      "subprocesses_counted": sum(r["modes"][m]["subprocesses"] for r in rows),
                      "hits": sum((r["modes"][m]["cache"] or {}).get("hits", 0) for r in rows),
                      "misses": sum((r["modes"][m]["cache"] or {}).get("misses", 0) for r in rows),
                      "bypassed": sum((r["modes"][m]["cache"] or {}).get("bypassed", 0) for r in rows),
                      "integrity_rejections": sum((r["modes"][m]["cache"] or {}).get("integrity_rejections", 0) for r in rows),
                      "bookkeeping_s": round(sum((r["modes"][m]["cache"] or {}).get("bookkeeping_seconds", 0) for r in rows), 2),
                      "wrong_branch_outcomes": sum(len(r["modes"][m]["invalid"]) for r in rows)}
        if m != "independent":
            rs = [r["modes"]["independent"]["wall_s"] / max(r["modes"][m]["wall_s"], 1e-9) for r in rows]
            ratios[m] = {"total_speedup": round(summary["independent"]["wall_sum_s"] / summary[m]["wall_sum_s"], 3),
                         "mean_task_speedup": round(statistics.mean(rs), 3),
                         "median_task_speedup": round(statistics.median(rs), 3),
                         "wins": sum(x > 1 for x in rs), "losses": sum(x <= 1 for x in rs)}
    ordered = sorted(rows, key=lambda r: r["modes"]["independent"]["wall_s"])
    third = len(ordered) // 3
    for label, part in (("cheap_third", ordered[:third]), ("middle_third", ordered[third:-third]),
                        ("expensive_third", ordered[-third:])):
        cross[label] = {m: round(statistics.mean(r["modes"]["independent"]["wall_s"] / max(r["modes"][m]["wall_s"], 1e-9)
                                                 for r in part), 3) for m in names if m != "independent"}
        cross[label]["independent_mean_wall_s"] = round(statistics.mean(r["modes"]["independent"]["wall_s"] for r in part), 2)
    out = {"summary": summary, "ratios": ratios, "crossover": cross, "rows": rows,
           "elapsed_s": round(time.time() - t0, 1)}
    save("interleaved_repaired.json", out)
    print(json.dumps({k: out[k] for k in ("summary", "ratios", "crossover")}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
