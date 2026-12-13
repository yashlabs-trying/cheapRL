# TRL and veRL mechanism analysis (Phase 5.7)

**Sources read (local checkouts, read-only):**
- TRL `5ae498c`, `trl/trainer/grpo_trainer.py` and `grpo_config.py`.
- veRL `bb7ae42`, `verl/trainer/ppo/core_algos.py` and `trainer/config/algorithm.py`.

Both are Apache-2.0. **No source code was copied into cheapRL.** Only algorithmic definitions were compared, and the comparisons are executed in `scripts/phase5/math_p5.py`.

## Mechanism table

| mechanism | TRL | veRL | cheapRL Phase 5 | decision |
|---|---|---|---|---|
| group advantage | (r − mean) / (std + 1e-4), `scale_rewards="group"` default; Bessel (sample) std | (r − mean) / (std + ε), `norm_adv_by_std_in_grpo=True`; `torch.std` = Bessel | (r − mean) / (std + 1e-4); **population std by default**, `sample_std=True` gives Bessel | Kept both and made the choice explicit. They differ by a constant √((n−1)/n) per group (0.866 at G=4), which is only a learning-rate rescale under Adam's scale invariance. Verified exactly (`test_sample_std_is_a_constant_rescale`). |
| loss aggregation | default `loss_type="dapo"`: Σ token loss / tokens in the global batch | `loss_agg_mode` token-mean / seq-mean-token-sum / seq-mean-token-mean | token-mean over all trained tokens of the step (`ntok_norm`) = DAPO / TRL default | Kept. Matched to TRL in `math_p5.py` (B_trl column). |
| zero-variance groups | kept, with A = 0; they enter the token normalizer and still cost a forward and backward | kept, with A = 0, unless `filter_groups` (DAPO dynamic sampling) is on | **dropped when kl_beta = 0** (exactly zero gradient, saves compute); **kept with A = 0 when kl_beta > 0**, because the KL term still has a gradient there | Changed in Phase 5. Phase 4 dropped them even with KL, which silently removed KL regularization on those prompts. See the analysis below. |
| dynamic sampling | not built in | `filter_groups`: re-generate until enough mixed groups | `TrainConfig.dynamic_sampling`: redraw zero-variance groups up to `max_resample` times; the extra tokens are counted in `generated_tokens` | Implemented (about 25 lines). Its learning value is reported only where measured (LEARNING_QUALIFICATION). |
| clip-higher | `epsilon_high` | `clip_ratio_high` | `clip_high` | Already present. |
| KL estimator | k3 (`exp(ref−lp) − (ref−lp) − 1`) and a bias-corrected variant | several (`kl_penalty`: kl, abs, mse, low_var_kl = k3) | k3 | Kept. TRL's bias-corrected default is a different estimator, reported (not judged) in `math_p5.py`. |
| truncated completions | `mask_truncated_completions` | — | not masked: a truncated answer is simply verified, and usually fails | Not adopted; no measured problem at max_new=128–256. |
| multiple updates per batch | `num_iterations` (μ) with stored old log-probs | `ppo_epochs` | one update per batch; the ratio is ≈1, so clipping engages only through numerical drift | Not adopted. The measured CPU cost is dominated by rollout, so μ > 1 would be the cheap lever. Left as a documented, unmeasured option rather than speculative code. |
| entropy-based token selection | `top_entropy_quantile` | — | — | Not adopted (no measured problem). |
| inference/training mismatch correction | vLLM importance-sampling correction (`vllm_importance_sampling_*`) | rollout correction | the behaviour log-probs come from the same HF weights; measured decode-vs-training drift ≤ 6.4e-5 | Not needed while the rollout runs on HF. It would be required if vLLM generated the rollouts (VLLM_REVERSE_ENGINEERING.md). |
| distributed infrastructure | Accelerate / DeepSpeed | Ray, FSDP, Megatron, vLLM/SGLang workers | none | **Not recreated**, per the Phase 5 rules. |

## Zero-variance groups under KL (exact)

`math_p5.py::zero_variance_semantics` uses an fp64 tiny Qwen2 and two groups: one all-correct (zero variance) and one mixed.

- **kl_beta = 0:** dropping the zero-variance group equals keeping it, up to the exact factor N_kept / N_all. With Adam this is a pure learning-rate rescale.
- **kl_beta > 0:** dropping it changes the gradient direction. Keeping it is exact.

The Phase 5 trainer therefore keeps those groups when kl_beta > 0 (`tests/test_trainer.py::test_zero_variance_groups_dropped_without_kl_kept_with_kl`).

Numbers are in MATHEMATICAL_REGRESSION.md.

## What was deliberately not adopted

- Ray, FSDP, Megatron, rollout-worker separation, and vLLM weight-sync services: distributed veRL infrastructure, excluded by the Phase 5 rules and with no single-CPU benefit.
- TRL's `Trainer`/Accelerate stack: cheapRL's trainer is 266 lines with every knob in one dataclass. TRL is used only as an external comparison (isolated venv).
- Liger / fused kernels: a GPU-specific dependency. The chunked loss (CHUNKED_LOSS.md) is the dependency-free equivalent for the memory problem actually measured.
