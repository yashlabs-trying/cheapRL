# Round 1 training: cheapRL GRPO → cheapRL-Qwen-Engineer-V1

**What this is.** One-shot executable reinforcement learning (Track A). Each episode is one model reply. The harness parses the reply into an action script, runs it in the bubblewrap sandbox, and the hidden verifier returns a 0/1 outcome reward. **This is not multi-turn agent RL**, and nothing below claims it is.

## Configuration (`results/phase6/train/v1/args.json`)

| Setting | Value |
|---|---|
| Model | Qwen2.5-Coder-0.5B-Instruct @ `ea3f2471…` (fp32, CPU, 4 threads) |
| Adapter | LoRA rank 8, alpha 16, on q/k/v/o (all layers), initialised from seed 0 |
| Algorithm | cheapRL `Trainer`: GRPO with group-normalised advantages (population std), token-level loss, clip 0.2, no KL penalty (β = 0; KL to base is logged as a monitor), grad-clip 1.0 |
| Batch | 4 prompts × G = 4 samples = 16 completions per step, T = 1.0, max_new 320 |
| Learning rate | 2e-5 (AdamW). Phase 5 used 1e-5; this was doubled **before** training because the learning-signal diagnostic predicted only about 7% of groups would carry a gradient. This is the only hyperparameter chosen from a measurement, and that measurement was on train tasks. |
| Task pool | All 300 train tasks (30 templates), in a fixed seeded epoch-wise order. The script asserts every task is in the train split. |
| Planned budget | 60 steps or 5.5 h, whichever comes first |
| Safety | Checkpoint after every step (atomic `ckpt.pt`), snapshot every 20 steps, stop below 1,200 MB free RAM |

## What happened

**Stop.** Training stopped after **55 of 60 steps** (4.19 h of step time). Free RAM fell to 1,179 MB, below the 1,200 MB floor, so the run saved its checkpoint and exited, as designed. Step 55's rollout took 1,488 s against a median of about 245 s: the host had started paging. Stopping there was the right call, and no step was lost. **V1 is the step-55 adapter.**

**Checkpoint selection, on dev only.** Steps 20, 40 and 55 each scored dev pass@1 2/30, the same as base and on the same two tasks (B6_revert-01/02). The pre-set tie-break (the most-trained checkpoint, then the lowest truncation rate: 0.167 at step 55 vs 0.200 at step 20) picked step 55.

**How little the policy changed.** Greedy dev outputs that were byte-identical to base:
- step 20: 26/30;
- step 40: 21/30;
- step 55: 17/30.

| Quantity | Value |
|---|---|
| Steps / groups / completions | 55 / 220 / 880 |
| Verified successes during training | **14 / 880 (1.6%)**, on 11 distinct tasks |
| Useful (mixed-reward) groups | **13 / 220 (5.9%)**. The diagnostic had predicted 6.8%. |
| Optimizer updates that changed the policy | **11** (policy_version 11; steps 22 and 29 each had 2 useful groups) |
| Steps with zero gradient | 44 / 55 (80%) |
| Reward, mean per 11-step window | 0.006, 0.017, 0.028, 0.006, 0.023 (no trend) |
| Valid-action rate (sample records) | 76.4% in steps 1–27, 71.9% in steps 28–55 |
| EOS rate (finished before max_new) | 82.0% mean |
| Entropy (first 10 / last 10 steps) | 0.667 / 0.734 |
| KL to base (monitor, step 31) | 3.0e-4 |
| Grad norm on update steps | 0.32–1.38; nonfinite values: none |
| clip_frac / ratio range | 0.0 at every step / ratio 1.000 ± 1.4e-5 (strictly on-policy: one update per rollout batch) |
| Generated tokens / trained tokens | 141,556 / 7,021 (5% of generated tokens reached the loss) |
| Time breakdown | rollout 3.96 h (95%), verification 0.13 h, loss/backward 0.09 h |
| Verifier executions / memo reuses | 649 / 3 (invalid actions are never executed) |
| Peak RSS / lowest available RAM | 2,453 MB / 1,179 MB (at the stop) |

**Where the successes came from.** The 14 training successes were spread across categories:

| Category | Template | Successes |
|---|---|---|
| Git (B) | B2 partial_commit | 3 |
| Git (B) | B4 cherry_pick | 2 |
| Git (B) | B1 branch_at | 1 |
| Config (D) | D2 toml_setting | 3 |
| Config (D) | D1 json_syntax | 2 |
| Python (A) | A1 | 1 |
| Python (A) | A3 | 1 |
| SQL (C) | C1 fix_query | 1 |

Workflow (F) and dependency (E) tasks had **zero** successes.

## Reading

**1. The policy barely moved.** Only 11 updates landed in 4.2 h, at 2e-5 learning rate, and they produced a KL of 3e-4. Entropy did not fall, and training reward shows no trend. Per the spec, training reward is not used as evidence of learning; the dev, diagnostic and blind evaluations are the measure.

**2. The bottleneck is reward sparsity (F2), not the optimizer.**
- 95% of wall time went to generating 141k tokens, of which 95% fell in zero-variance groups that carried no gradient.
- Most steps took about 4 minutes and taught nothing. The run worked as an expensive sampler.

**3. Numerical safety.**
- No nonfinite rewards or gradients reached the optimizer.
- There was no instability (F11): grad norm stayed ≤ 1.38 and entropy stayed stable.
- Zero-variance groups were skipped, not trained on.

**4. Runtime limit (F13) ended the run.** The 15.7 GB host had only about 2–2.5 GB free with the model loaded, and free RAM crossed the safety floor at step 55. Memory, not time, is what limits CPU training on this host.

**5. Accounting.** All 880 completions count toward the training cost, including the 94% in zero-variance groups. No groups were redrawn (dynamic sampling off).

## Files
- `results/phase6/train/v1/`:
  - `log.jsonl`: per-step diagnostics;
  - `samples.jsonl`: every completion with reward, verifier detail and sandbox output;
  - `args.json`;
  - `adapter_step020.pt`, `adapter_step040.pt`, `adapter_step055.pt` (exported from `ckpt.pt`).
- Snapshots and checkpoints are git-ignored. Only the selected V1 adapter, about 4 MB, is kept in git.
