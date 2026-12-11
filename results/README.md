# Raw results

All files are produced by the scripts in `../scripts/` and are machine-readable.

| File | Produced by | Contents |
|---|---|---|
| `task_sweep.json` | `scripts/sweep_tasks.py` | correctness gate for all 100 tasks (reference and optimized) |
| `engine_summary.json` | `scripts/run_engine_bench.py` | cold/warm summaries for independent/env/tests/cache/full |
| `engine_cold.json`, `engine_warm.json` | `run_engine_bench.py` | per-task rows for cold and warm passes |
| `engine_component_ablation.json` | 100-task env/tests modes | isolated environment vs test/build reuse |
| `component_ablation.json` | same run | summary |
| `interleaved.json` | `scripts/run_interleaved.py 40` | fair 40-task, order-rotated comparison |
| `ablations.json` | `scripts/run_ablations.py` | env, model prompts/KV/batching, training, scheduling |
| `gradient_equivalence.json` | equivalence sweep | 2–32 branches, fp64 errors and token reuse |
| `model_memory.json` | model RSS/KV probe | process memory and KV bytes |
| `tiny_rl.json` | `python -m cheaprl.training.demo_rl` | tiny-model GRPO learning curve |
| `real_training.json` | `python -m cheaprl.benchmarks.real_training 8 30 2` | 30-task real-model eval + LoRA GRPO |
| `tiny_rl_L2_200.json`, `tiny_rl_L2_400.json` | parameter sweep | 200 vs 400 steps |
| `real_training_smoke.json` | smoke run | 1 train / 2 held-out / 1 step pipeline check |
| `engine_store/`, `engine_store_ab/`, `interleaved_store/` | benchmark engines | artifact stores and caches (git-ignored) |

Reproduction commands are listed in the top-level `README.md` and in each report.
