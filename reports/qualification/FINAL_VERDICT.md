# Final verdict: Phase 4 industry qualification

**Branch and baselines**
- Branch: `qualification/industry-benchmark`, from repaired `20377fb`.
- Frozen reference `90fd51a` is untouched.
- **No production code was modified.** This was audit-first; every change is in `scripts/qualification/` and the reports.
- Nothing was pushed.

## Area verdicts

| # | area | verdict | basis |
|---|---|---|---|
| 1 | GRPO mathematical correctness | **GO** | All 3 cheapRL paths match an independent fp64 reference to about 1e-15 on 13 edge cases plus optimizer, accumulation and isolation checks. Equal to TRL dapo to fp32. |
| 2 | Objective parity with TRL / veRL | **GO** | Differences (Bessel std, zero-variance groups, bias-corrected KL) are classified as definitional or as a different algorithm. |
| 3 | Source quality / dead code | **CONDITIONAL GO** | 21 findings. About 1,250 lines removable (demo_rl, legacy real_training GRPO with the lr=1e-3 collapse default, scheduler pipeline, trajectory tree). |
| 4 | KV cache correctness | **GO** | Greedy outputs identical to reference; deterministic. |
| 5 | KV cache memory | **CONDITIONAL GO** | Within 2% of ideal; 70–91% fewer KV bytes. Process-memory gain vs Transformers prefix reuse ≤ 4.5% at 0.5B. |
| 6 | KV cache speed | **NO GO as a speed claim** | Transformers prefix reuse is faster in 5/8 configs; cheapRL is 2.6× slower at low sharing. |
| 7 | Packed training, dense | **GO** | Exact; 2.2× update speedup on identical samples (3–9× in Phase 3). |
| 8 | Tree attention path | **NO GO (CPU)** | Never faster or smaller in a feasible configuration; backward up to 1.9× slower. |
| 9 | Large-group memory | **CONDITIONAL GO** | The (8,256,256) failure is trunk activations (≈ 3.9 GB) plus logits (≈ 4.6 GB). A chunked loss is exact and makes it feasible. |
| 10 | Execution cache, supported workload | **GO** | 3.05×, 100/100 correct, 0 incorrect reuse in 1,100 hits. The independent SQLite design gives an equal 3.06×. |
| 11 | Execution cache safety | **CONDITIONAL GO** | Open: F-01 tar traversal, F-18 thread race, F-19 timeouts cached, F-21 ignored-dir / undeclared-env false hits. |
| 12 | Generated-code execution | **BLOCKED** in cheapRL's own executors; **CONDITIONAL GO** with the qualification bwrap sandbox | 12/13 attacks contained; inode flood bounded by the CPU limit only. |
| 13 | Scheduling | **GO (no scheduler)**; PARTIAL statistics | Simplest competitive strategy: length-aware fixed batches, 1.97× sequential throughput, −47% p95 latency. vLLM continuous batching: 2.4× more. One run per strategy. |
| 14 | vLLM comparison | **cheapRL inferior on inference** | vLLM CPU fp32 with prefix caching is faster in 7/8 shared-prefix configs (1.2–2.0×), with 100% identical greedy outputs. Continuous batching is 18.7 tok/s vs 7.7 for the best HF strategy. |
| 15 | veRL comparison | **PARTIAL** | Source audit plus upstream advantage function executed. GPU training UNTESTED. |
| 16 | End-to-end pipeline speed | **CONDITIONAL GO** | 1.29× vs frozen-runtime control (same samples); 2.0× vs TRL matched. 1 seed, 1 repeat. |
| 17 | Learning effectiveness | **UNTESTED** | Base pass@1 10% sealed / 30% dev; no training run long enough to measure learning. |

**Overall: CONDITIONAL GO for systems; UNTESTED for learning.** No learning superiority is claimed.

## Top 5 advantages

1. Shared-prefix packed training: exact, 2.2–9× faster updates, with no Transformers or TRL equivalent.
2. Group-shared KV stored once: within 2% of ideal bytes, 1–50 ms fork.
3. Execution-result cache: 3.05× on fork-heavy verification, 0 incorrect reuse.
4. Lean pipeline: 2.0× faster than TRL GRPO end to end on CPU at matched settings, partly by skipping zero-signal groups.
5. Numerically faithful: computes in the model's dtype; fp64-exact paths.

## Top 5 weaknesses

1. Per-token Python decode loop: 76% of step time. Slower than Transformers prefix reuse in 5/8 configs and than vLLM with prefix caching in 7/8 (measured).
2. Cache safety defects (F-01, F-18, F-19, F-21).
3. No chunked loss: large groups fail on memory.
4. Narrow diagnostics: no entropy; `kl_to_base=0` reported when not measured.
5. Leftover code: a duplicate GRPO path with a dangerous default, and an unused tree path, trajectory tree and scheduler.

## Critical defects found

- **F-01 (security):** tar path traversal in `ReuseCache._restore_tar`.
- **F-04:** `real_training.train_grpo` still defaults to `lr=1e-3`, the collapse recipe.
- **F-21:** cache false hits through `.venv` / `node_modules` and undeclared env.
- **F-18:** SQLite thread race.
- **Harness, fixed:** sandbox infrastructure failures were scored as wrong answers (FAILURE_ATLAS #20). Fixed and rescored before any training.

## Bottlenecks (ranked)

| rank | bottleneck | share of e2e wall |
|---|---|---|
| 1 | rollout decode | 76% |
| 2 | sandbox reward round-trips | 19% |
| 3 | training matmuls | – |
| 4 | activation and logit memory | – |
| 5 | model load | – |

## Components to remove

| component | lines |
|---|---|
| `training/demo_rl.py` | – |
| legacy GRPO in `benchmarks/real_training.py` (or at least its lr=1e-3 default) | – |
| tree-attention training path (CPU) | – |
| `scheduling/pipeline.py` | 232 |
| `trajectory/tree.py` | 615 |

## Algorithms and techniques to adopt

1. **Chunked LM-head loss** (from TRL / Liger): measured exact, −13% peak, fixes the S=256 failure.
2. **Activation checkpointing of the trunk** for large groups.
3. **Dual-clip and a log-ratio clamp** (from veRL).
4. **Entropy and clip-region logging** (from TRL).
5. **Independent cache keying:** no ignore list, full env, interpreter identity, never cache timeouts.
6. **Batched sandbox verification:** one WSL call per group.

## Differentiation that survives the comparison

- **What cheapRL is:** the only one of the four that, on one CPU, shares the prompt across a GRPO group in both rollout and training, *and* reuses verified execution results across forks, with exact math.
- **What cheapRL is not:** a faster inference engine.

## Smallest next phase

1. **Fix the five open defects:** F-01, F-04, F-18, F-19, F-21. Each is a few lines.
2. **Adopt the chunked loss.**
3. **Delete the dead and unused code.**
4. **Replace the per-token decode loop:** use vLLM as the rollout engine where available, otherwise batched `batch_repeat_interleave` decoding with length-aware batching. Re-measure.
5. **Run the prepared extended-learning plan** (`qualify.py extended-learning`; 3 seeds × 3 conditions, resumable) on a machine with more free RAM. Learning remains the unanswered question.
