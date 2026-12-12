# Mathematical correctness qualification

- **Raw data:** `results/qualification/math_qual.json`
- **Reproduce:**
  ```
  competitors/.venv-trl/Scripts/python.exe scripts/qualification/math_qual.py
  ```
  About 67 s. TRL is installed from commit `5ae498c` (version 1.21.0.dev0) in an isolated venv.

## Objective aligned across implementations

All implementations use TRL's `loss_type="dapo"`, which is cheapRL's token-mean objective:

```
loss = Σ_{i,t} m_it · ( −min(r_it·A_i, clip(r_it, 1−ε, 1+ε)·A_i) + β·k3_it ) / N_tokens
r_it = exp(logp_θ − logp_old),   logp at sampling temperature T,   k3 = e^(ref−lp) − (ref−lp) − 1,   ε = 0.2
```

| id | implementation |
|---|---|
| A | Independent PyTorch reference, written for this test; uses no cheapRL code. |
| B | TRL's real `GRPOTrainer._compute_loss`, on a constructed trainer. |
| C | cheapRL independent path. |
| D | cheapRL dense packed path. |
| E | cheapRL tree packed path. |

Test model: a tiny Qwen2 (2 layers, hidden 32, real Qwen vocabulary of 151,936) in **fp64**, with fp64 RMSNorm. All implementations receive identical advantages, old log-probs, reference log-probs and masks.

## Predeclared tolerances

| implementation | loss relative | gradient relative L2 | parameters after 3 Adam steps | post-update logits |
|---|---|---|---|---|
| fp64 implementations | ≤ 1e-10 | ≤ 1e-9 | ≤ 1e-10 | ≤ 1e-8 |
| TRL | ≤ 1e-5 | ≤ 1e-5 | ≤ 1e-4 | ≤ 1e-4 |

TRL is held to fp32 tolerances because it returns per-token log-probs in **float32 by design**, even for an fp64 model. I measured 5.9e-7 absolute against the fp64 reference on identical inputs, and confirmed the model stays fp64 inside the trainer. The tolerances were set after that measurement and before the judged runs.

## Results

Each cell is |Δloss| / gradient relative L2 versus reference A.

| case | tokens | B TRL | C cheapRL independent | D cheapRL dense | E cheapRL tree | verdict |
|---|---|---|---|---|---|---|
| single-token prompt | 14 | 7.2e-08 / 7.6e-07 | 1.0e-15 / 2.0e-15 | 5.6e-16 / 2.0e-15 | 6.7e-16 / 2.2e-15 | PASS |
| variable completion lengths (1–9) | 27 | 1.5e-07 / 7.3e-07 | 3.3e-16 / 2.9e-15 | 3.3e-16 / 2.7e-15 | 1.1e-16 / 3.0e-15 | PASS |
| variable prompt lengths, 2 groups (TRL left-pads) | 28 | 1.2e-08 / 8.4e-07 | 9.7e-16 / 3.3e-15 | 5.0e-16 / 3.5e-15 | 6.1e-16 / 4.1e-15 | PASS |
| all-correct group + mixed group | 27 | 2.5e-08 / 8.2e-07 | 6.9e-17 / 2.2e-15 | 1.8e-16 / 2.3e-15 | 1.2e-16 / 3.1e-15 | PASS |
| all-incorrect group + mixed group | 27 | 2.0e-09 / 1.2e-06 | 5.3e-16 / 2.6e-15 | 6.5e-16 / 2.4e-15 | 4.9e-16 / 2.6e-15 | PASS |
| near-zero reward variance (1e-7) | 12 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | PASS |
| extreme rewards (±1e6) | 14 | 9.6e-08 / 6.7e-07 | 6.1e-16 / 2.4e-15 | 7.2e-16 / 2.0e-15 | 3.9e-16 / 1.8e-15 | PASS |
| temperature 0.7 | 14 | 2.2e-07 / 1.4e-06 | 5.6e-17 / 2.3e-15 | 1.9e-16 / 2.4e-15 | 4.2e-16 / 2.7e-15 | PASS |
| temperature 1.3 | 14 | 1.2e-07 / 7.5e-07 | 1.7e-16 / 2.8e-15 | 3.6e-16 / 2.8e-15 | 6.1e-16 / 2.9e-15 | PASS |
| active clipping (old log-prob noise σ=0.6) | 18 | 4.3e-07 / 1.3e-06 | 3.1e-16 / 1.2e-15 | 8.6e-16 / 2.6e-15 | 1.7e-16 / 9.3e-16 | PASS |
| EOS-truncated loss mask | 14 | 1.2e-07 / 7.4e-07 | 2.8e-16 / 2.6e-15 | 7.8e-16 / 2.7e-15 | 2.8e-16 / 2.7e-15 | PASS |
| nonzero KL (β=0.04), matched classic k3 | 18 | 9.2e-08 / 7.0e-07 | 2.8e-17 / 2.9e-15 | 2.8e-17 / 2.9e-15 | 2.8e-17 / 3.0e-15 | PASS |
| ragged group of 8 (lengths 1–9) | 40 | 1.9e-09 / 7.5e-07 | 5.6e-17 / 2.7e-15 | 5.6e-17 / 2.8e-15 | 1.4e-16 / 2.4e-15 | PASS |

Additional checks:
- **Gradient cosine similarity:** ≥ 1 − 1e-12 for C, D and E in every case.
- **Three Adam updates (lr 1e-3, fixed old log-probs, so ratios leave 1 and clipping engages):**

  | implementation | parameter max \|Δ\| | post-update logit max \|Δ\| | greedy agreement |
  |---|---|---|---|
  | C, D, E | ≤ 2.4e-14 | ≤ 6.7e-14 | 100% |
  | TRL | 9.5e-6 | 2.2e-5 | 100% |

- **Gradient accumulation:** two per-group `backward()` calls with a global token normalizer equal one batch (relative 2.6e-15).
- **Sibling attention isolation:** changing sibling branch tokens changes branch-A log-probs by exactly **0.0** in both the dense and tree paths.
- **Entropy:** the reference entropy equals TRL's logged entropy to 7 digits in every case (for example 6.697768 vs 6.6977687). cheapRL does **not compute entropy** (diagnostic gap; see FULL_SOURCE_AUDIT F-12).

## Definitional differences (different algorithms, not defects)

| item | cheapRL | TRL (default) | effect |
|---|---|---|---|
| Group standard deviation | population (÷n) | Bessel-corrected (÷(n−1)) | TRL advantages are √((n−1)/n) times cheapRL's: 0.866 at G=4 and 0.935 at G=8 (measured exactly). With Adam, only the relative scale matters; it changes the effective clip and grad-clip regime slightly. |
| Zero-variance groups | dropped: no tokens in the denominator, and no batch slot under dynamic sampling | kept with A=0, so their tokens count in `num_items_in_batch` | With mixed batches, TRL's effective step is smaller by n_informative/n_all tokens. Shown equal when cheapRL is given TRL's denominator. |
| KL term | classic GRPO k3 | `use_bias_correction_kl=True`: k3 × importance ratio (unbiased reverse-KL gradient, DeepSeek-V3.2) | On identical inputs, TRL's default differs by gradient relative 4.4e-3 (cosine 0.99999). Matches to fp32 precision with the flag off. |
| Log-prob precision | the model's dtype (fp64 here, fp32 in production) | always fp32 | Explains every ~1e-6 TRL difference above. |
| Near-zero variance | var < 1e-12 means the group is dropped | std ≈ 5e-8, so A ≈ 1e-3 | Both give negligible gradients. |

## Verdict

**GO.** No unexplained loss or gradient discrepancy:
- cheapRL's three paths are numerically identical to an independent fp64 reference, at the 1e-15 level, across all 13 edge cases, multi-step optimization, gradient accumulation and sibling isolation.
- cheapRL is the same algorithm as TRL with `loss_type="dapo"`, `scale_rewards="group"` and `use_bias_correction_kl=False`, apart from the Bessel factor and the zero-variance-group denominator. Both are documented, deliberate differences.

The real-model fp32 check from the previous phase also holds: gradient relative error 3.3e-5 (dense) and 3.4e-5 (tree), in `results/repair/real_grad_equiv.json`.
