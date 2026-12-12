# RL Failure Root Cause (10/30 → 4/30, A×30 → D×30)

Experiment: `scripts/repair/rl_collapse_diag.py`. Raw data: `results/repair/rl_collapse_diag.json`.

Setup: the original configuration was rebuilt exactly (8 dev multiple-choice tasks, 4 samples at T=0.9, 3 tokens, seed 1, LoRA r=4 on q/v, AdamW lr 1e-3, 2 steps, clip 0.2, grad-clip 1.0). The script then replayed **counterfactual updates on the same frozen rollouts from the same LoRA initialization**. Every policy measurement uses the full first-token distribution on all 30 held-out prompts: letter probabilities, entropy, and KL from the initial policy.

## 1. Reproduction

| | before | after (lr 1e-3, 2 steps) |
|---|---|---|
| greedy choices | A×30 | D×30 |
| mean P(A) / P(D) | 0.881 / 0.022 | 0.153 / 0.567 |
| entropy (nats) | 0.47 | 1.17 |
| KL(π₀‖π) mean | 0 | **1.43** |
| verified success | 7/30 | 5/30 |

The collapse reproduces. (The absolute counts differ slightly from 10→4 because `valid_fast` labels are timing-based and were re-measured; see §4.)

## 2. What the rollouts contained

* 8 groups × 4 samples. 29/32 samples chose "A" (the base model puts 0.88 probability on "A" for *every* prompt, whatever the content).
* **Informative groups: 1/8.** The only group with reward variance was `A-dedupe_order-p1`, with choices `[A, D, A, A]` and rewards `[0, 1, 0, 0]`.
* One group (`fibonacci-p2`) was all-correct by accident, because its correct letter happened to be A. Six groups were all-wrong. 7/8 of the sampling compute produced zero gradient.

## 3. Counterfactuals (same rollouts, same init)

| condition | held-out greedy | KL from init | update norm (2 steps) | verified |
|---|---|---|---|---|
| original AdamW lr 1e-3 | D×30 | 1.427 | 0.31 + 0.36 | 5 |
| AdamW lr 3e-4 | A×23, D×7 | 0.472 | 0.09 + 0.12 | 8 |
| AdamW lr 1e-4 | A×30 | 0.043 | 0.031 + 0.040 | 7 |
| AdamW lr 5e-5 | A×30 | 0.010 | 0.016 + 0.020 | 7 |
| AdamW lr 1e-5 | A×30 | 0.0004 | 0.003 + 0.004 | 7 |
| lr 1e-3, **EOS-truncated** responses | D×30 | 1.427 | identical | 5 |
| lr 1e-3, **flipped advantages** | **A×30 (P(A)=1.000, entropy 1e-4)** | 1.207 | identical | 7 |
| **SGD** lr 1e-3 | A×30 | 0.0003 | 0.001 + 0.001 | 7 |

## 4. Causal conclusions

1. **Direction: a single informative group defined a global letter prior.** The one rewarded sample said "D". The gradient that raises log π("D" | that prompt) is dominated by prompt-independent features (the model's letter choice barely depends on content). The update therefore raised "D" on *all* prompts. With the advantages flipped, the identical update magnitude drove the policy to "A" with probability 1.000 everywhere. The model learned a position bias, not a task skill: the signal had nothing task-specific to latch onto.
2. **Magnitude: AdamW's normalized step made one noisy group produce a huge policy move.** On the first step Adam's update is ≈ lr·sign(g) for every LoRA coordinate, whatever the gradient's statistical weight. One 12-token group therefore moved every adapter weight as much as a large batch would have. At lr 1e-3 the first step already pushed the step-2 importance ratios to mean 4.47 (50% clipped), so the clipped objective could not restrain the second step either: PPO clipping only acts *after* the policy has moved. SGD with the same lr and grad-clip barely moved the policy (KL 3e-4). Lowering the AdamW lr to ≤1e-4 kept KL ≤ 0.04 and removed the collapse, **but also produced no improvement**.
3. **Not causal: post-EOS tokens.** Generation continued past `<|im_end|>` and trained one extra `\n` token per sample. Truncating at EOS left the outcome unchanged (KL 1.4265 vs 1.427), because those tokens have probability ≈1 and contribute ≈0 gradient. It is still an implementation defect and is fixed (generation now stops at EOS).
4. **Contributing: the task and evaluation were not learnable or trustworthy.**
   * The base policy is content-blind (P(A)=0.88 everywhere), so the informative-group rate is 1/8 and the signal is one sample.
   * `correct = valid[0].letter if valid else "A"`. Tasks with no verified-valid option silently counted "A" as correct (2 of 30 here), so the original "10/30" partly rewarded the A bias. A constant-"A" policy scores 9/30 on that label metric versus 7/30 verified.
   * Labels come from wall-clock timing (`valid_fast` speedup threshold), so they are noisy across runs.
   * Train and held-out tasks are the same 25 families with a different size parameter, which is template leakage.
5. **Secondary defect: behavior-policy probabilities.** Samples were drawn at T=0.9 but logged under T=1, so π_old was not the sampling distribution. The first-step ratio was still 1 (both sides T=1), so this did not cause the collapse, but it biases the estimator. It is fixed: logprobs are now computed from `logits / T` on both sides, as in TRL.

**Mathematical correctness of the engine was not the cause.** The ratio is 1.0000008 at step 0, the loss sign and clip direction are correct, and the packed and independent objectives agree (see `REAL_MODEL_GRADIENT_EQUIVALENCE.md`). The failure is the **learning recipe (optimizer step size relative to signal) combined with an unlearnable, position-biased task with one informative group**.

## 5. Consequences for the repair

* Do not train on the original multiple-choice optimization benchmark. Use an executable, learnable, template-split suite (`agent_tasks.py`) and measure informative-group rates before training.
* Use small AdamW steps (≤1e-4 for LoRA here) with a step-size or KL diagnostic every update. Never update from a batch that contains one informative group.
* Stop generation at EOS. Log behavior logprobs at the sampling temperature.
* Evaluate by verified execution only, with no label fallback.
