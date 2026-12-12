# RL recipe experiments

## Raw data and reproduction

- **Raw data:**
  - `results/repair/rl_comparison.json`: the summary.
  - Per-run JSON and logs: `results/repair/{v2_grpo_s0,v2_grpo_s1,v2_sft_s0,v2_rft_s0,v2_grpo_dyn_s0}.json` and the matching `.log` files.
  - Invalid first-protocol runs: `grpo_lr1e-4_s{0,1}.json`.
  - Collapse diagnosis: `rl_collapse_diag.json`.
  - Frozen evaluation: `frozen_eval_v2.json`.
- **Reproduce:**
  - `bash scripts/repair/run_rl_v2.sh` runs all five corrected runs and resumes if interrupted.
  - `python scripts/repair/mcnemar.py <run>` gives the paired significance test.

## Setup (identical for every run unless noted)

- **Model and adapter:** Qwen2.5-0.5B-Instruct, fp32 on CPU, LoRA rank 8 on q/k/v/o, AdamW with weight decay 0, grad-clip 1.0.
- **Schedule:** 12 steps × 8 prompts. GRPO uses G=8 at T=1.0.
- **Training batch:**
  - Plain GRPO: zero-variance groups count against the batch and are dropped from the loss.
  - Dynamic sampling: resamples until it has informative groups, at most 2× the prompts, and stops at an **equal sampled-token budget** (15,734 tokens).
- **Task suite:** `cheaprl/benchmarks/agent_tasks.py`.
  - Four executable families: deps (build order checked by a simulator), config (validator), repair (choose the patch that makes a real test pass), and repair_ood (unseen bug types).
  - The train, dev and test splits use disjoint names and wording.
  - Test is 64 tasks and dev is 32.
- **Evaluation (protocol v2):**
  - Greedy decoding. Repair tasks get one corrective second attempt after seeing the test failure.
  - **Repair tasks count only if solved under all 4 cyclic rotations of the options**, so a constant-letter policy scores 0.
  - In training, every sampled group gets a random option rotation.
- **Significance:** exact two-sided McNemar test on per-task before/after outcomes on the held-out test set.

## Why protocol v1 results are void

The first two GRPO runs, under unrotated evaluation, reported held-out gains that looked significant: 12→20/64 (p=0.008) and 12→25/64 (p=0.007). Inspection showed these were letter-prior shifts:
- The frozen model answered "B" on 31 of 32 repair test tasks.
- After seed-1 training it answered "A" on all 32.
- The test answer key held few B answers, while the dev key held many. That is why dev *fell* (13→8) while test rose.

This is the problem-1 failure mode reappearing in the new suite. Those numbers are kept as evidence and **must not be read as learning**.

## Results (protocol v2, frozen baseline: dev 5/32, test 8/64)

| run | dev | test | test deps / config / repair / ood | gained / lost | p | dominant repair answer | informative rate | groups used | sampled tokens | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| frozen | 5 | 8 | 2 / 6 / 0 / 0 | – | – | BBBB (27/32) | – | – | – | – |
| GRPO s0 | 6 | 6 | 1 / 5 / 0 / 0 | 0 / 2 | 0.50 | DDDD (27/32) | 0.57 | 55 | 15,453 | 1,235 |
| GRPO s1 | 7 | 13 | 3 / 10 / 0 / 0 | 5 / 0 | 0.06 | BBBB (31/32) | 0.55 | 53 | 15,057 | 1,246 |
| SFT (oracle demos) | 7 | 8 | 3 / 5 / 0 / 0 | 2 / 2 | 1.00 | DDDD (26/32) | – | 96 | 0 | 929 |
| RFT (own verified successes) | 6 | 7 | 2 / 5 / 0 / 0 | 0 / 1 | 1.00 | DDDD (15/32) | 0.63 | 60 | 15,637 | 1,456 |
| GRPO + dynamic sampling | 6 | 9 | 2 / 7 / 0 / 0 | 1 / 0 | 1.00 | BBBB (8/32) | 0.68 | 64 in 8 steps | 16,124 | 1,727 |

## Findings

1. **No method produced statistically significant held-out improvement at this budget.**
   - This includes SFT on 96 verified oracle demonstrations.
   - The best result, GRPO seed 1, gained +5 on config and deps with p=0.06. It did not replicate on seed 0, which lost 2.
2. **Repair is not learned by any method.**
   - Every trained model still answers one letter regardless of option order.
   - Training only moves *which* letter it is (B→D for seed 0, SFT and RFT). A 0.5B model with a rank-8 adapter and 96 examples does not learn to read the code.
3. **GRPO no longer collapses destructively.**
   - Test moved −2 to +5 vs the frozen 8, compared with the original 10/30 → 4/30.
   - The update norm is a stable 0.05 per step, and the clip fraction is 0 because training is single-epoch and on-policy.
4. **Dynamic sampling at equal token budget:**
   - It produced 64 informative groups vs 53–55 (about +18% learning signal per sampled token), with an informative rate of 0.68 vs 0.55–0.57.
   - The outcome (+1) is not distinguishable from plain GRPO. It costs more wall time per token because of extra prompt prefills.
5. **Cost per improvement:** not defined. No run produced a significant improvement, so a denominator would be noise. Sampling cost is about 15K tokens and 320–430 s per 12-step run, and evaluation is 57–66% of wall time.

## Requested comparisons not run

- **LR set:** only 1e-4 ran under protocol v2. lr 1e-3 is the collapse reproduction; 3e-4, 1e-4, 5e-5 and 1e-5 KL drift is in `rl_collapse_diag.json`.
- **Shaped vs binary reward:** implemented (`shaped_reward=true`) but not run, to save time.
- **Conventional (unshared-prefix) GRPO cost:** not rerun. Real-model fwd+bwd is 5× slower unshared (76 s vs 15 s; REAL_MODEL_GRADIENT_EQUIVALENCE.md), and the shared-vs-unshared sampling cost is in PERSISTENT_KV_EXPERIMENTS.md.
- **Policy entropy:** not logged by the trainer. The diagnosis run logged it (entropy collapse to 1e-4 under flipped advantages).

## Recipe recommendation

- **Settings:** lr 1e-4 (LoRA r8), std-scaled group advantages (eps 1e-4), zero-variance groups dropped, temperature-consistent logprobs, token-mean loss, single on-policy epoch, binary verified reward, option rotation for multiple-choice tasks.
- **Dynamic sampling:** optional.
- **Evaluation:** use position-invariant evaluation for any multiple-choice family.
