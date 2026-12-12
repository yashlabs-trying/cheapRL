# TRL comparison

**Setup**
- TRL at `5ae498c` (1.21.0.dev0), installed from the clone into the isolated venv `competitors/.venv-trl`.
- cheapRL's production dependencies are unchanged.
- Upstream code was run, with nothing reimplemented: `GRPOTrainer._compute_loss`, `_get_per_token_logps_and_entropies`, and `GRPOTrainer.train()`.

## 1. Objective alignment (MATHEMATICAL_CORRECTNESS.md)

| TRL option | value used for the matched objective | TRL default | cheapRL |
|---|---|---|---|
| `loss_type` | dapo | dapo | token-mean (≡ dapo) |
| `scale_rewards` | group | group | group (population std) |
| `beta` | 0 (0.04 in the KL case) | 0.0 | `kl_beta` |
| `use_bias_correction_kl` | **False** | True | not available (classic k3) |
| `epsilon` | 0.2 | 0.2 | 0.2 |
| `num_iterations` | 1 | 1 | 1 |
| `importance_sampling_level` | token | token | token |
| `temperature` | matched (0.7 / 1.0 / 1.3 tested) | 1.0 | log-probs at the sampling T |
| `mask_truncated_completions` | False | False | caller masks |

**Result:** with these settings, TRL and cheapRL compute the same loss and gradient to TRL's fp32 precision on all 13 edge cases:
- |Δloss| ≤ 4.3e-7;
- gradient relative error ≤ 1.4e-6;
- 3 Adam steps: parameter difference 9.5e-6, 100% greedy agreement.

| remaining difference | classification |
|---|---|
| Bessel std (advantages × √((n−1)/n)) | definitional |
| zero-variance groups kept at A = 0 and counted in the token normalizer | definitional |
| fp32 log-probs | precision |
| `use_bias_correction_kl=True` (default; gradient relative 4.4e-3 from classic k3) | **different algorithm** |

## 2. Documented defaults vs matched configuration

| | TRL defaults | TRL matched |
|---|---|---|
| learning rate | 1e-6 | 1e-5 |
| adapter | full fine-tune (no LoRA) | LoRA r8 |
| KL | β 0, bias-corrected (inactive at β 0) | β 0, classic k3 |

- **Matched run: done.** In END_TO_END_BENCHMARK, TRL matched is 240.8 s for 4 steps, against 117.9 s for cheapRL.
- **Documented-defaults run: UNTESTED (time-boxed).** A full fine-tune of 494M parameters needs about 6 GB of AdamW state in fp32, which does not fit this host's 1–4 GB free memory. A smaller footprint would require changing defaults, which defeats the purpose. The script supports it: `trl_grpo_freetext.py --defaults`.
- **SFTTrainer: UNTESTED.** It is not needed for any GRPO claim; the SFT and RFT conditions belong to the extended-learning plan.

## 3. Where TRL is better

| capability | TRL | cheapRL |
|---|---|---|
| loss variants | 10+, plus off-policy correction, Liger chunked loss | one |
| diagnostics | entropy, clip regions, per-step timing, completion statistics | narrower |
| generation backends | vLLM colocate / server, paged `generate_batch` | HF model + `SegmentedCache` only |

## 4. Where cheapRL is better (measured, on this CPU)

| measurement | cheapRL vs TRL | caveat |
|---|---|---|
| end-to-end pipeline wall | **2.0× faster** | one seed, one repeat (PARTIAL) |
| generation | 1.22× faster | different samples |
| per-step update overhead | much lower | the bulk of the gap is TRL updating on zero-signal groups plus per-step overhead |
| log-prob precision | full fp64 when the model is fp64 | TRL casts to fp32 |

## 5. Ideas worth adopting from TRL

1. **Chunked LM-head loss** (Liger-style). It is exactly what fixes the (8,256,256) crash; see ATTENTION_BENCHMARK.
2. **Entropy and clip-region logging.**
3. **`mask_truncated_completions` as an explicit option.**
