"""PHASE 5 rerun (copy of the Phase 4 cache_bench.py): A no cache, C Phase 5 production cache (security-repaired:
full-env + executable identity + live tree key, post-run side-effect check, locked SQLite), D independent SQLite.
B (frozen engine emulation) is not rerun: the frozen behaviour cannot be reproduced on the repaired cache; its
Phase 4 number is quoted from results/qualification/cache_bench.json.

Original: Execution-cache benchmark on the 100-task suite (Phase 4, section 10). Rotating mode order per task.

  A independent   : no cache; fresh workspace + one subprocess per check (each check executed exactly once)
  B frozen        : frozen-90fd51a engine behaviour (durable store, build step, double execution on a miss)
  C repaired      : repaired engine (20377fb): digest-verified non-durable store, one execution per miss
  D independent_sqlite : independent content-addressed SQLite cache (cache_adversarial.IndependentCache design,
                    keyed on full tree with NO ignore list + full env + interpreter identity, cwd-normalized)
Raw: results/qualification/cache_bench.json
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from cheaprl.benchmarks.runner import BenchEngine, run_check  # noqa: E402
from cheaprl.benchmarks.tasks import build_tasks  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts" / "qualification"))
from cache_adversarial import IndependentCache  # noqa: E402


class IndependentEngine(BenchEngine):
    """Same task flow as the repaired engine; only the result cache is replaced."""

    def __init__(self, root):
        super().__init__(root, repaired=True)
        self.ind = IndependentCache(Path(root) / "ind.sqlite")
        self.hash_s = 0.0
        exe = Path(sys.executable)
        st = exe.stat()
        self.ident = json.dumps({"exe": str(exe), "size": st.st_size, "mtime": st.st_mtime_ns,
                                 "env": sorted(os.environ.items())}, sort_keys=True)

    def _run_cached(self, ws, *, op):
        t0 = time.perf_counter()
        key = hashlib.sha256((op + self.ident + IndependentCache._tree(ws.root)).encode()).hexdigest()
        self.hash_s += time.perf_counter() - t0
        row = self.ind.db.execute("SELECT rc,out,sha FROM r WHERE key=?", (key,)).fetchone()
        if row and hashlib.sha256(row[1]).hexdigest() == row[2]:
            self.ind.hits += 1
            payload = json.loads(row[1]); payload["cached"] = True; payload["wall_s"] = 0.0
            self.cache.stats.hits += 1
            return payload
        self.ind.misses += 1; self.cache.stats.misses += 1
        payload = run_check(ws.root)
        blob = json.dumps({k: v for k, v in payload.items() if k not in ("cached", "wall_s")}).encode()
        self.ind.db.execute("INSERT OR REPLACE INTO r VALUES(?,?,?,?)", (key, 0, blob, hashlib.sha256(blob).hexdigest()))
        payload["cached"] = False
        return payload


def main(n=100):
    tasks = build_tasks()[:n]
    root = ROOT / "results" / "phase5" / "cache_bench_store"
    import shutil
    shutil.rmtree(root, ignore_errors=True)
    engines = {"A_independent": (BenchEngine(root / "A"), "independent"),
               "C_phase5": (BenchEngine(root / "C", repaired=True), "cache"),
               "D_independent_sqlite": (IndependentEngine(root / "D"), "cache")}
    names = list(engines)
    rows = []
    t0 = time.time()
    for i, spec in enumerate(tasks):
        order = names[i % len(names):] + names[:i % len(names)]
        rec = {"task": spec.id, "category": spec.category, "modes": {}}
        for m in order:
            eng, mode = engines[m]
            r = eng.run_task(spec, mode).as_dict()
            rec["modes"][m] = {"wall_s": r["wall_s"], "subprocesses": r["subprocesses"], "ok": r["ok"],
                               "hits": (r["cache_stats"] or {}).get("hits", 0),
                               "misses": (r["cache_stats"] or {}).get("misses", 0),
                               "wrong": sum(b["ok"] != b["expected_ok"] for b in r["branches"])}
        rows.append(rec)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{n} {time.time() - t0:.0f}s", flush=True)
    summ = {}
    for m in names:
        w = [r["modes"][m]["wall_s"] for r in rows]
        summ[m] = {"correct_tasks": sum(r["modes"][m]["ok"] for r in rows),
                   "wrong_branch_outcomes": sum(r["modes"][m]["wrong"] for r in rows),
                   "wall_sum_s": round(sum(w), 2), "subprocesses": sum(r["modes"][m]["subprocesses"] for r in rows),
                   "hits": sum(r["modes"][m]["hits"] for r in rows), "misses": sum(r["modes"][m]["misses"] for r in rows)}
        if m != "A_independent":
            ratios = [r["modes"]["A_independent"]["wall_s"] / max(r["modes"][m]["wall_s"], 1e-9) for r in rows]
            summ[m]["speedup_total"] = round(summ["A_independent"]["wall_sum_s"] / summ[m]["wall_sum_s"], 3)
            summ[m]["speedup_median_task"] = round(statistics.median(ratios), 3)
            summ[m]["tasks_faster_than_A"] = sum(x > 1 for x in ratios)
            summ[m]["hit_rate"] = round(summ[m]["hits"] / max(1, summ[m]["hits"] + summ[m]["misses"]), 3)
    summ["D_independent_sqlite"]["hash_s"] = round(engines["D_independent_sqlite"][0].hash_s, 2)
    c = engines["C_phase5"][0].cache.stats.as_dict()
    summ["C_phase5"]["cache_stats"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()}
    for eng, _ in engines.values():
        eng.close()
    out = {"summary": summ, "rows": rows, "seconds": round(time.time() - t0, 1)}
    (ROOT / "results" / "phase5" / "cache_bench_p5.json").write_text(json.dumps(out, indent=1))
    shutil.rmtree(root, ignore_errors=True)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
