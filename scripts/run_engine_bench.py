"""Run the 100-task engine benchmark, cold and warm, and print a summary."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cheaprl.benchmarks.runner import run_suite, summarize

OUT = Path("results")
OUT.mkdir(exist_ok=True)
root = OUT / "engine_store"
root.mkdir(exist_ok=True)

t0 = time.time()
cold = run_suite(modes=("independent", "cache", "full"), root_dir=root, tag="engine_cold")
print("COLD", json.dumps(summarize(cold), indent=1), flush=True)

warm = run_suite(modes=("cache", "full"), root_dir=root, tag="engine_warm")
print("WARM", json.dumps(summarize(warm), indent=1), flush=True)

summary = {
    "cold": summarize(cold),
    "warm": summarize(warm),
    "cold_elapsed_s": cold["elapsed_s"],
    "warm_elapsed_s": warm["elapsed_s"],
    "wall_clock_s": time.time() - t0,
}
(OUT / "engine_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({"done": True, "seconds": round(time.time() - t0, 1)}))
