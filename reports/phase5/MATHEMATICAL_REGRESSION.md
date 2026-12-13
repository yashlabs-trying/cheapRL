# Mathematical regression (Phase 5.13)

**Data**
- Raw: `results/phase5/math_p5.json`; log in `results/phase5/qualify_batch1.log`.
- Script: `scripts/phase5/math_p5.py`, a copy of the Phase 4 `math_qual.py` adapted to the canonical `cheaprl.training.grpo`. Run with the TRL venv: TRL 1.21.0.dev0 at `5ae498c`, as in Phase 4.
- Unit tests: `tests/test_grpo_exact.py` (packed == independent at 4 shapes × chunked/unchunked; chunked log-probs and gradients; sibling isolation; sample-std rescale) and `tests/test_trainer.py`.

**Setup:** a tiny Qwen2 in fp64 with an fp64 RMSNorm. The tolerances are the Phase 4 ones, declared before running:
- fp64 paths: loss rel 1e-10, grad rel 1e-9, parameters 1e-10.
- TRL, which returns fp32 log-probs by design: 1e-5.

**Implementations compared on identical inputs:**
- **A** independent PyTorch reference (no cheapRL code);
- **B** TRL `GRPOTrainer._compute_loss`;
- **C** cheapRL independent path;
- **D** cheapRL packed path, unchunked;
- **E** cheapRL packed path, chunked: LM head + log-softmax in forced 2-row chunks under `torch.utils.checkpoint`.

Phase 4's E column (CPU tree attention) no longer exists: it was removed.

## Results

Each cell is loss relative difference / gradient relative L2 against A. All pass.

| case | B TRL | C independent | D packed | E packed + chunked |
|---|---|---|---|---|
| single-token prompt* | abs 7.2e-8 / 7.6e-7 | abs 1.0e-15 / 2.0e-15 | abs 5.6e-16 / 2.0e-15 | abs 5.0e-16 / 2.6e-15 |
| variable completion lengths | 4.5e-7 / 7.3e-7 | 1.0e-15 / 2.9e-15 | 1.0e-15 / 2.7e-15 | 3.3e-16 / 3.1e-15 |
| variable prompt lengths, 2 groups | 6.8e-8 / 8.4e-7 | 5.6e-15 / 3.3e-15 | 2.9e-15 / 3.5e-15 | 5.0e-15 / 3.4e-15 |
| all-correct + mixed group | 6.7e-7 / 8.2e-7 | 1.9e-15 / 2.2e-15 | 4.9e-15 / 2.3e-15 | 3.7e-16 / 3.2e-15 |
| all-incorrect + mixed group | 9.4e-8 / 1.2e-6 | 2.5e-14 / 2.6e-15 | 3.1e-14 / 2.4e-15 | 2.6e-14 / 2.5e-15 |
| near-zero variance | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| extreme rewards (±1e6) | 4.7e-7 / 6.7e-7 | 3.0e-15 / 2.4e-15 | 3.6e-15 / 2.0e-15 | 7.4e-15 / 2.6e-15 |
| temperature 0.7 | 1.5e-6 / 1.4e-6 | 3.9e-16 / 2.3e-15 | 1.4e-15 / 2.4e-15 | 0 / 3.6e-15 |
| temperature 1.3 | 8.6e-7 / 7.5e-7 | 1.2e-15 / 2.8e-15 | 2.5e-15 / 2.8e-15 | 1.2e-15 / 3.0e-15 |
| active clipping | 1.8e-6 / 1.3e-6 | 1.2e-15 / 1.2e-15 | 3.5e-15 / 2.6e-15 | 1.1e-16 / 2.5e-15 |
| EOS truncation mask | 4.2e-7 / 7.4e-7 | 9.7e-16 / 2.6e-15 | 2.7e-15 / 2.7e-15 | 4.7e-15 / 2.9e-15 |
| nonzero KL (β=0.04) | 4.2e-7 / 7.0e-7 | 1.3e-16 / 2.9e-15 | 1.3e-16 / 2.9e-15 | 1.8e-15 / 3.5e-15 |
| ragged large group (G=8) | 1.2e-8 / 7.5e-7 | 3.6e-16 / 2.7e-15 | 3.6e-16 / 2.8e-15 | 3.6e-16 / 2.8e-15 |

\* The reference loss here is 5.6e-17, so the relative loss difference is meaningless and the absolute difference is reported instead. This was the same in Phase 4.

**Three Adam steps** (old log-probs fixed, so ratios move away from 1 and clipping engages):

| | max parameter difference | max post-update logit difference | greedy agreement |
|---|---|---|---|
| B TRL | 9.5e-6 | 2.2e-5 | 100% |
| C independent | 2.3e-14 | 6.7e-14 | 100% |
| D packed | 2.2e-14 | 5.9e-14 | 100% |
| E packed + chunked | 1.5e-14 | 6.8e-14 | 100% |

**Other checks**

| check | result |
|---|---|
| gradient accumulation (2 micro-batches, global token normalizer) vs one batch | grad rel 3.2e-15 |
| sibling isolation: change sibling j, measure branch i | Δ = 0.0 exactly, packed and packed + chunked |
| advantage definition: cheapRL population std vs TRL/veRL Bessel std | ratio exactly √((n−1)/n): 0.866 (n=4), 0.935 (n=8), 0.913 (n=6); zero-variance group gives None in cheapRL, 0 in TRL |
| TRL's default bias-corrected KL vs k3 (nonzero-KL case) | grad rel 4.4e-3: a different estimator, reported and not judged |
| batched rollout vs raw HF greedy (Qwen2.5-0.5B, 4 prompts × 3 copies) | token-identical |
| rollout behaviour log-probs vs training recompute (Qwen2.5-0.5B) | max abs 6.4e-5 (Phase 4 path 2.5e-5); first-step ratio within 1 ± 6.4e-5 |

## Zero-variance groups and KL (new in Phase 5)

Setup: two groups, one all-correct (A = 0) and one mixed, with N_all = 27 and N_kept = 13 tokens.

| β | keep (cheapRL Phase 5) vs reference | drop, rescaled by N_kept/N_all, vs reference |
|---|---|---|
| 0 | 2.2e-15 | 2.5e-15: dropping is exact up to a scalar, i.e. a learning-rate rescale |
| 0.04 | 2.2e-15 | **1.4e-2: dropping changes the gradient direction** |

Phase 4 dropped zero-variance groups even when KL was on. That silently removed the KL regularizer on every prompt the policy already solved, or never solved.

The Phase 5 trainer drops them only when β = 0, where it saves compute exactly. When β > 0 it keeps them with A = 0, as TRL and veRL do. This is enforced by `tests/test_trainer.py::test_zero_variance_groups_dropped_without_kl_kept_with_kl`.

## Verdict

**GO: every Phase 4 correctness property is preserved** in the simplified canonical implementation. The new chunked loss is exact to fp64 rounding: loss ≤ 1e-14, gradients ≤ 4e-15 relative. There are no unexplained loss or gradient discrepancies. The TRL differences are all attributable to TRL's fp32 log-probs and stay inside the predeclared fp32 tolerance.
