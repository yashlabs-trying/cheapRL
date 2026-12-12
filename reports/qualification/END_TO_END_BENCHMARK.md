# End-to-end GRPO pipeline benchmark: free-text executable tasks

**Data**
- Raw: `results/qualification/e2e/*/steps.jsonl`, `run_summary.json` and `trl_summary.json`.
- Queue log: `results/qualification/queue2.log`.
- Entry point: `python scripts/qualification/qualify.py component e2e`.

**Matched setup (all four systems)**

| aspect | setting |
|---|---|
| model | Qwen2.5-0.5B-Instruct fp32, CPU, 4 threads |
| adapter | LoRA r8 / α16 on q, k, v, o |
| optimizer | AdamW, lr 1e-5, no weight decay, grad-clip 1.0 |
| objective | dapo token-mean, ε 0.2, β 0, group-std advantages |
| sampling | G = 4, temperature 1.0, ≤ 128 new tokens |
| schedule | 4 steps × 1 prompt; identical train-task order (seed 0) |
| reward | binary hidden-test success in the bwrap sandbox, with the infra-safe client |
| runs | one heavyweight process at a time |

**Systems**

| system | rollout | loss |
|---|---|---|
| **repaired** (cheapRL 20377fb) | shared-prefix `SegmentedCache` | packed dense loss |
| **frozen_ctrl** (frozen-runtime control) | the same repaired code with frozen-style runtime: per-sequence decoding, no prefix sharing | independent per-sequence loss |
| **independent** (matched baseline) | HF `generate` batched (prompt repeated G times) | per-sequence loss; no cheapRL runtime path |
| **TRL matched** | upstream `GRPOTrainer` + PEFT LoRA, matched hyperparameters | TRL's own |

repaired and frozen_ctrl draw **identical samples** (per-branch generators), so their difference is pure runtime.

**Not run: the frozen 90fd51a code itself.** Its trainer is multiple-choice and letter-based and cannot run this task format without new adapter code. **UNTESTED.** frozen_ctrl is the closest runtime control available.

## Wall time by stage (sum over 4 steps, seconds; model load excluded)

| stage | repaired | frozen_ctrl | independent | TRL matched |
|---|---|---|---|---|
| rollout / generation | **89.4** | 113.9 | 94.2 | 108.7 |
| reward (sandbox) | 22.5 | 25.6 | 25.6 | 29.2 |
| loss forward | 2.4 | 5.4 | 6.2 | 33.6 (`compute_loss`, all 4 steps)\* |
| backward | 3.1 | 6.9 | 6.9 | (in `training_step`) |
| optimizer | 0.1 | 0.0 | 0.1 | (in `training_step`) |
| other overhead | ≈ 0.4 | ≈ 0.7 | ≈ 0.7 | ≈ 66 (TRL old-logps, bookkeeping, backward) |
| **training wall** | **117.9** | 152.5 | 133.7 | 240.8 |
| tokens generated | 532 | 532 | 835 | 574 |
| generation rate | 5.95 tok/s | 4.67 tok/s | 8.86 tok/s† | 5.28 tok/s |
| optimizer updates | 1 | 1 | 1 | 4\* |

\* TRL keeps zero-variance groups (A = 0) and still runs forward, backward and optimizer on them; cheapRL skips them. That is part of TRL's extra cost, and it is a definitional difference (MATHEMATICAL_CORRECTNESS.md).

† HF batched generate also computes padded positions after early EOS, so it decodes about 4 × 128 slots per step. Its rate per *useful* token is not comparable to the others.

## Reading the result (component speedups are not added together)

1. **Same samples, different runtime.** repaired is **1.29× faster** than frozen_ctrl end to end: 117.9 s vs 152.5 s. Rollout is 1.27× faster and the training update 2.2× faster (5.5 s vs 12.3 s).
2. **Matched independent baseline.** repaired is 1.13× faster (117.9 vs 133.7 s) over different samples (independent generated 57% more tokens), so this ratio is indicative only.
3. **TRL.** repaired is 2.0× faster than TRL matched (117.9 vs 240.8 s). About 60% of TRL's gap comes from updating on zero-signal groups and its per-step overhead, not from generation speed (108.7 vs 89.4 s).
4. **Reward verification is 19% of cheapRL's wall time,** about 1.4 s per sandbox call through WSL. After rollout it is the second bottleneck.
5. **Model load is excluded from all comparisons.** cheapRL's measured load (54–74 s) includes the first `transformers` import under memory pressure. TRL's 4.5 s excludes its imports. They are not comparable.

## Limitations

- **Repeats.** One repeat and one seed per system; the protocol requires ≥ 5 repeats with confidence intervals. **PARTIAL.**
- **Learning.** 4 steps yield 1–4 updates. No learning claim is made from these runs (LEARNING_QUALIFICATION.md).
