# Removed complexity (Phase 5.12)

**Data:** `results/phase5/arch_before.json` and `results/phase5/arch_after.json`, produced by `python scripts/phase5/arch_metrics.py LABEL`.

## Headline

| metric | before (`165c9b9`) | after |
|---|---|---|
| package lines (`cheaprl/**/*.py`) | 5,601 | **2,577 (−3,024, −54%)** |
| files | 31 | 20 |
| GRPO loss implementations | 4 (`real_training`, `grpo_hf` ×2, `tree_pack`) | **1 objective**, with two call paths: packed (production) and independent (reference and tests) |
| decode loops | 4 (`LocalModel.generate`, `agent_rl.sample_group`, `segkv.decode_branches`, `kv` extend) | **1** (`inference.rollout.sample_groups`) |
| mandatory dependencies | `numpy>=1.24` (unused by the package) | **none**; training uses the `model` extra (torch, transformers) |
| scheduler | `scheduling/pipeline.py` (232 lines) | removed |
| import latency (`import cheaprl.training.trainer, cheaprl.artifacts`, median) | 7.9 s | 3.0 s |
| config surface | scattered keyword arguments | one dataclass, `TrainConfig` (16 fields) |

The removal is larger than the 1,000–1,250-line target. Each item below is justified by a measurement or an import graph, not by line count. Security fixes added 393 lines: `archive.py`, `sandbox.py` and `_bwrap_runner.py`.

## What was removed, and why

| removed | lines | justification |
|---|---|---|
| `trajectory/tree.py` + `__init__` | 636 | Used only by the benchmark "full" mode, which measured neutral in Phase 4 (2.68× vs 2.64×) (F-08). |
| `training/tree_pack.py`, `tree_attention.py` | 378 | CPU tree attention: Phase 4 measured it slower than dense packing on every shape, and it failed unless the caller registered it first (F-05). The spec asked for it to be disabled or removed. |
| `training/grpo_hf.py` → merged into `training/grpo.py` | 163 | Duplicate GRPO (F-06). The canonical module keeps the one objective plus the packed and independent paths. |
| `training/demo_rl.py`, `tiny_model.py`, old tiny `grpo.py` | 248 (+170 replaced) | No importers (F-06); the tiny model lives in `tests/test_grpo_exact.py`. |
| `benchmarks/real_training.py` | 283 | lr=1e-3 collapse recipe, trained on multiple-choice letters (F-04, HIGH). |
| `benchmarks/agent_tasks.py` | 313 | Multiple-choice tasks invite letter-prior exploitation (F-10). Replaced by free-text executable tasks. |
| `training/agent_rl.py` → `training/trainer.py` | 258 → 266 (incl. the non-finite and checkpoint guards) | Rewritten as the single trainer: batched rollout, sandboxed rewards, KL-aware zero-variance handling, stability logs, resumable state. |
| `inference/segkv.py`, `kv.py` | 431 | Prefix KV dedupe: ≤ 4.5% process-memory saving at 0.5B, slower than HF prefix reuse in 5 of 8 configs (Phase 4 KV_CACHE_BENCHMARK). Superseded by batched `sample_groups`. Kept only as a script-local benchmark baseline. |
| `inference/prompts.py`, `batching.py` | 288 | Prompt-template and batching helpers with no production importer. Batching is now inside `sample_groups`. |
| `scheduling/` | 245 | Not imported by production code (F-07). Phase 4 scheduling: length-sorting helped only with privileged lengths. |
| `LocalModel.generate/prefill/extend/stats` | −164 | Duplicate decode path and self-reported counters. `model.py` is now 45 lines. |
| `environments`: `MemoryEnv`, `ContainerEnv`, backend probes | −198 | No production users. The Docker stub advertised an executor that was never qualified. The one supported executor for generated code is `Sandbox`. |
| `artifacts/cache.py` experiment cache and the separate `test()` path | −111 | No users. `test()` bypassed the audit gate (F-20). |
| tests of removed code | 9 files | Replaced by `test_grpo_exact.py`, `test_trainer.py` and `test_phase5_security.py` (+ updated `test_real_model_pack.py`). |

## What was kept although it is not on the training path

- **`benchmarks/runner.py` and `tasks.py` (612 lines):** the execution-cache benchmark engine, needed to requalify the cache (CACHE_CORRECTNESS.md). It is a candidate for moving out of the package, which is not done.
- **`artifacts/` (924 lines):** the content-addressed execution cache, a separate product feature. It is now security-correct but 7% slower than the independent design. See CACHE_CORRECTNESS.md for the follow-up recommendation.

## Code added (and justified)

| added | lines | measured problem → evidence |
|---|---|---|
| `inference/rollout.py` | 110 | 2.1–2.6× rollout throughput; compaction 1.7–1.9× (ROLLOUT_OPTIMIZATION) |
| chunked `token_logprobs` (in `grpo.py`) | ≈ 20 | (8,256,256) blocked in Phase 4 → see CHUNKED_LOSS |
| `training/trainer.py` | 247 | the single trainer (replaces `agent_rl.py`, 258); 266 lines |
| `artifacts/archive.py` | 110 | F-01 / F-02 (HIGH): 9 of 9 archive attacks rejected |
| `environments/sandbox.py` + runner | 173 | generated code must run isolated; 12 of 12 escapes contained; file flood capped |
