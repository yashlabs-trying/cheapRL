"""Run the reference (slow) and optimized (fast) implementation of every task.

This is the correctness gate for the benchmark itself:
  * every fast implementation must pass its checks;
  * baseline_ok tasks must pass with the slow implementation;
  * debugging tasks must fail with the slow implementation.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cheaprl.benchmarks.runner import materialize, run_check
from cheaprl.benchmarks.tasks import build_tasks, verify_suite_shape

tasks = build_tasks()
print(json.dumps(verify_suite_shape(tasks)))
bad = []
times = {"slow": 0.0, "fast": 0.0}
for i, t in enumerate(tasks):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        materialize(t, t.slow, root)
        base = run_check(root)
        materialize(t, t.fast, root)
        fast = run_check(root)
    ok_base = bool(base.get("ok")) == t.baseline_ok
    ok_fast = bool(fast.get("ok")) is True
    if base.get("seconds"):
        times["slow"] += base["seconds"]
    if fast.get("seconds"):
        times["fast"] += fast["seconds"]
    if not (ok_base and ok_fast):
        bad.append({"id": t.id, "baseline_ok": base.get("ok"), "expected": t.baseline_ok,
                    "fast_ok": fast.get("ok"), "error": (fast.get("error") or base.get("error") or "")[:400]})
    if (i + 1) % 10 == 0:
        print(f"{i + 1}/{len(tasks)}", flush=True)
print(json.dumps({"bad": bad, "bad_count": len(bad), "bench_seconds_slow": times["slow"],
                  "bench_seconds_fast": times["fast"]}, indent=1))
Path("results").mkdir(exist_ok=True)
Path("results/task_sweep.json").write_text(json.dumps({"bad": bad, "times": times}, indent=1))
sys.exit(1 if bad else 0)
