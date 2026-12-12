# Remaining bottlenecks

All of these were measured on this host: i5-1155G7, 4 cores, 15.7 GB RAM, CPU only, Windows.

## 1. Evaluation dominates RL wall time
- In the first GRPO run, evaluation took 1,212 s of 2,039 s (59%). Sampling took 505 s and training 225 s.
- The rotation-invariant evaluation (4 rotations per repair task) roughly doubles repair-eval cost. Frozen eval on the 64-task test set takes 528 s.
- **Done:** the frozen baseline evaluation is cached and reused.
- **Next:** evaluate the 4 rotations as one batched group that shares the code prefix, using SegmentedCache. This is untested.

## 2. Full-vocabulary log-probs at many scored positions
- A group with 2,048 scored positions crashed both packed paths (exit 139) at (8,256,256). Each fp32 copy of those logits is 2,048 × 151,936 × 4 B ≈ 1.24 GB.
- Probable cause: memory exhaustion in `_token_logprobs`. This is not confirmed with a profiler.
- **Fix candidate:** chunk the log-prob computation over positions, recomputing in backward. Expected to bound memory at about 1 chunk of logits.

## 3. Per-token MLP and projection cost on CPU
- Packed training costs about 40 ms per packed token for fwd+bwd.
- Attention is a minor share below T≈2K. This is why tree attention does not beat dense on CPU.
- No local remedy without a GPU.

## 4. Sampling: Python-level decode loop
- Group sampling takes about 8–11 s per group (G=8) through a per-token Python loop over SegmentedCache.
- Decode is 0.65–1.65× vs HF batched decode; it is faster only at N ≥ 16.

## 5. RL signal density
- The informative-group rate is 0.375–0.875 per step, and deps success is about 4%.
- Many sampled groups produce no gradient.
- Dynamic sampling addresses this (see RL_RECIPE_EXPERIMENTS.md).
- A deps curriculum or a smaller deps graph would raise it further. Not done, to avoid expanding the task suite.

## 6. Multiple-choice tasks invite prior collapse
- Any binary-reward multiple-choice family lets a policy gain reward by shifting a global letter prior. This is the problem-1 failure mode, and it reappeared on the repair family.
- **Now mitigated:** option rotation in training, plus rotation-invariant evaluation.
- Free-form families (deps, config) are the reliable learning signal.

## 7. Process start-up for checks (Windows)
- Each check subprocess costs about 0.5–1.1 s.
- The repaired cache wins anyway (2.64×).
- Warm workers were rejected for safety. On Linux, `fork` makes start-up much cheaper, so the profit margin would differ.

## 8. Things not measurable locally (BLOCKED)
- GPU attention kernels (FlashAttention, FlexAttention) and GPU memory behavior.
- No C++ compiler is available, so `torch.compile` and Triton are unavailable.
- Larger models: excessive downloads are excluded by the milestone rules.
