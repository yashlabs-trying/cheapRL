# Gradient Equivalence

## 1. Claim

Training on the packed shared-prefix tree is **the same objective** as training on independent trajectories, not a new algorithm. In float64 the loss, logits, and every parameter gradient agree to numerical noise.

This claim is only for the *mathematical* packing. It does not claim that reusing a detached inference KV cache during backpropagation is valid; our training path recomputes the packed prefix with grad enabled.

## 2. Method

Reference (`independent_gradients`, `cheaprl/training/tree_pack.py`):

* for each branch, run the model on `prefix + response` with causal attention;
* supervise positions `len(prefix)-1 .. len(prefix)+len(response)-2` (the first response token is predicted by the last prompt position);
* loss = mean NLL over supervised response tokens (observations may be masked);
* multiply by the branch weight, call `backward()`, accumulating gradients.

Candidate (`packed_gradients`):

* one sequence `prefix + response_1 + ... + response_N`;
* additive block mask: prefix↔prefix causal, branch *i* → prefix + itself causal, never to another branch;
* positions restart at `len(prefix)` per branch;
* the first response token of every branch is scored from the single shared last-prefix logits (boundary term), summed per branch;
* loss = weighted sum of per-branch means; one `backward()`.

Both models are identical copies in float64. Data includes unequal lengths, unequal weights, and masked observation positions (every third token masked in the `masked_observations` runs).

## 3. Results (`results/gradient_equivalence.json`)

Seeds 42–72, prefix length 16, suffix lengths cycling 5–8, masked observations on.

| branches | tokens independent | tokens packed | token reduction | loss diff | grad max abs | grad max rel | logit max abs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 43 | 27 | 37.2% | 0.0 | 8.9e-16 | 2.1e-07 | 2.2e-16 |
| 4 | 90 | 42 | 53.3% | 0.0 | 1.3e-15 | 8.7e-07 | 2.5e-16 |
| 8 | 180 | 68 | 62.2% | 0.0 | 2.4e-15 | 1.2e-06 | 2.6e-16 |
| 16 | 360 | 120 | 66.7% | 0.0 | 8.0e-15 | 2.9e-06 | 3.3e-16 |
| 32 | 720 | 224 | 68.9% | 0.0 | 2.1e-14 | 1.0e-05 | 3.3e-16 |

The tests assert `loss_diff < 1e-9`, `grad_max_abs < 1e-9`, logits `< 1e-9`. Observed errors are 5–8 orders of magnitude smaller.

Additional runs (`tests/test_training.py`): 6 branches over 5 seeds with prefix length 17 and lengths `[3,9,4,12,5,7]`, all within tolerance. Two branches with masked observations and unequal weights also match.

## 4. GRPO equivalence (clipping active)

`tests/test_training.py::test_grpo_packed_matches_independent_including_clipping` uses a perturbed old policy so the PPO ratio leaves the trust region:

* rewards `[0.0, 0.4, 1.0, 0.2, 0.7]`, 5 branches, masked observations;
* old logprobs from a perturbed model;
* independent GRPO loss vs packed GRPO loss differ by `< 1e-8`;
* gradients differ by `< 1e-8` max absolute.

This covers the actual training objective, not just plain NLL.

## 5. Real-model forward equivalence

`tests/test_real_model_pack.py` packs 8 branches on Qwen2.5-0.5B-Instruct (fp32, CPU), with a long system prompt:

* max `|packed logits − independent logits|` = **8.58e-5** (tolerance `2e-4`);
* an earlier 2-branch probe produced exactly 0. The difference is fp32 reduction-order noise, not a mask/position error.

Real-model *gradient* equivalence was not run: a 0.5B full backward for 8 branches is GPU-scale work and the tiny fp64 oracle is the stronger test. This is a resource limitation, not a claim of equivalence.

## 6. Why the boundary term matters

If the first response token were dropped from supervision, both paths would still agree with each other but both would optimize a different objective than the reference GRPO implementation (which trains on response tokens). Early versions of our own packing had this bug. `pack_shared` stores `first_targets`/`first_masks`, and `packed_loss`/`packed_grpo_loss` score them from `logits[prefix_len-1]`. The real-model test and the loss comparison would fail if this regressed.

## 7. Practical limits

* The packed attention mask is `O(T²)`; 32 branches of 20 tokens already means a 656×656 mask per layer. Memory grows quadratically even though token work decreases.
* Packing helps when the shared prefix is long relative to unique suffixes. With prefix 16 and suffixes 5–8, reduction is 37–69%. With no shared prefix, reduction is 0 and the mask overhead is pure cost.
* The reduction is in **token work**, not wall-clock on every backend. On CPU tiny models, the measured backward speedup was 5.03×; on a GPU with large batches, the crossover must be re-measured.
