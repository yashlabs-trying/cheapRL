# Ablation study (Phase 5, A0–A10)

**How to read this report**
- Each row isolates one change and cites the measurement that isolates it.
- Speedups are **not** added or multiplied; the combined pipeline is measured directly (A10).
- "Not separately measured" means the change was never run alone end to end. Its effect is only visible inside A10 or a micro-benchmark.
- Line counts are package lines (`cheaprl/`).

| id | change | runtime | memory | correctness | learning impact | code + / − | dependency |
|---|---|---|---|---|---|---|---|
| A0 | Phase 4 baseline (`165c9b9`) | e2e 113.5 s (×1), 428.4 s (×4) | update (8,256,64) 5,214 MB; (8,256,256) BLOCKED | exact math; **security defects F-01–F-04, F-18–F-21** | none verified | 5,601 lines | numpy mandatory |
| A1 | security-corrected baseline: archive validation, bubblewrap sandbox, cache keys, audit gate | A1 alone not separately timed e2e. Sandbox jobs 5.53 s → 1.08 s per 16 once batched (A8). Cache bench: Phase 5 cache 2.67× vs Phase 4's 3.05×; Phase 4's extra speed came from false hits | tmpfs `/work` ≤ 64 MiB per job | 9 / 9 archive and 12 / 12 sandbox attacks contained; cache false hits only out of contract | none | +393 (archive 110, sandbox 120, runner 53, keys +42 …) | none (bwrap is a WSL system binary) |
| A2 | one canonical GRPO + trainer; dead code removed | not separately measured (same dense algorithm) | — | packed == independent ≈1e-15 fp64; 3-step Adam ≈2e-14 | none | −3,024 net (package 5,601 → 2,577) | numpy dropped |
| A3 | batched multi-group rollout (`sample_groups`), `logits_to_keep=1` | micro 2.1–2.6× (≥ 4 groups, fixed length); in training 1.46–1.56× | −700 MB prefill logits; KV now ×G (computed 15 → 90 MB at 4×4×228 tokens) | greedy token-identical to raw HF; log-prob drift 6e-5 (fp32 batch noise) | none | +110 (rollout.py) vs −431 segkv/kv and −164 in model.py | — |
| A4 | length-aware batching | **not adopted**: Phase 4 showed it helps only with privileged future lengths (forbidden online). Replaced by finished-row compaction: 1.66–1.89× tok/s on EOS workloads; decode slots 768 → 382 | — | greedy identical with and without compaction | none | ≈15 lines inside rollout.py | — |
| A5 | chunked LM-head loss | 0% at 256 MiB (15.5 → 15.3 s); 64 MiB 13.8 s | 256 MiB: −3% (8,256,64), +1% (8,1024,16). **64 MiB (new default): −19% (8,256,64)**, −1% (8,1024,16); enables long responses (predicted −2.8 GB at (8,256,256)) | fp32 grad rel ≤ 9e-6; fp64 1e-14 | none | ≈20 | — |
| A6 | activation checkpointing (opt-in) | update +28–52% (≈ +4–8% e2e) | **−30% / −42%** peak; (8,256,256) completes at 3.8 GB | grad rel 4.9e-6 (8,1024,16) | none | 2 lines (config flag) | — |
| A7 | simplified, security-correct execution cache | cache bench 2.67× vs no cache (wall 669 → 250 s) | — | 100 / 100 correct, 0 wrong | none | cache.py 341 → 230 | — |
| A8 | batched sandbox + verdict reuse | reward stage 3.2× (×1) and 5.4× (×4) e2e; 5.1× micro | — | identical verdicts; transient outcomes never memoized | none | 45 (Verifier) | — |
| A9 | dynamic sampling (resample zero-variance groups, ≤ 3 draws) | train wall +24% (334 → 414 s) for 10 instead of 6 useful groups: **1.35× less wall per useful group** | — | exact (only changes which groups are trained) | **UNTESTED** for learning (signal efficiency measured, learning not) | ≈12 | — |
| A10 | **combined Phase 5** | **1.28×** vs A0 (89.0 vs 113.5 s; 334.2 vs 428.4 s); **2.44×** vs TRL | update peak −19% with the 64 MiB default at (8,256,64), −30–42% with A6 | all of the above | **UNTESTED** (single-seed pilot only, not significant) | 2,577 lines total | zero mandatory dependencies |

## A9: dynamic sampling, measured

Setup: 4 steps × 4 prompts × G = 4 on the train split, `kl_every=1`, 3 repeats each, rewards identical across repeats.

| | plain | dynamic |
|---|---|---|
| train wall (median of 3; CV) | 334.2 s (7%) | 413.7 s (1%) |
| useful groups / draws / generated tokens | 6 / 4 / 3,218 | 10 / 12 / 5,808 |
| rollout tok/s | 12.6 | 17.8 |
| wall per useful group | 55.7 s | 41.4 s |

Data: `results/phase5/e2e/phase5_b4_dyn_r*`.

A pass@k-based model predicted the opposite (yield per draw 0.31 → 0.20). It is kept in LEARNING_DIAGNOSTICS §2 as a documented wrong prediction.

Default stays off until a learning run shows the extra useful groups translate into learning.

## Removed because they add complexity without measured benefit

- CPU tree attention (slower in every feasible configuration).
- segkv / kv (≤ 4.5% memory, slower in 5 of 8 configurations).
- The scheduling pipeline.
- The tree/trajectory dedupe (neutral, 2.68× vs 2.64×).
- MemoryEnv and ContainerEnv.
- Duplicate GRPO implementations.
- The lr=1e-3 "real training" recipe.

See REMOVED_COMPLEXITY.md.
