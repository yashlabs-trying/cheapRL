# Real agent learning results

**Question:** does the repaired GRPO actually improve a real model on held-out, executable agent tasks?

**Answer: not demonstrably at the local budget. The original destructive collapse is gone.**

## Held-out evaluation

- 64 test tasks (16 per family) plus 32 dev tasks.
- The splits are disjoint from training by names, wording and, for repair_ood, bug types.
- Success means the answer *executes correctly*:
  - deps: the build simulator finishes.
  - config: the validator passes.
  - repair: the real unit test passes after the chosen patch.
- Repair tasks are scored under all 4 option rotations.

## Frozen model vs trained models

Test results are out of 64, dev out of 32.

| model | test | dev | significant vs frozen? |
|---|---|---|---|
| frozen Qwen2.5-0.5B-Instruct | 8 | 5 | – |
| GRPO seed 0 | 6 | 6 | no (p=0.50) |
| GRPO seed 1 | 13 | 7 | no (p=0.06) |
| SFT, 96 oracle demos | 8 | 7 | no |
| RFT | 7 | 6 | no |
| GRPO + dynamic sampling | 9 | 6 | no |

Details, costs and per-family numbers are in RL_RECIPE_EXPERIMENTS.md.

## What the evidence supports

- **The training pipeline is correct.**
  - Gradients equal the independent reference: < 1e-11 in fp64 and about 3e-5 on the real fp32 model.
  - Advantages, clipping, masking and temperature handling are unit-tested.
  - The KV policy-version key prevents stale reuse.
- **The collapse is fixed.** The original failure (10/30 → 4/30, A×30 → D×30, KL 1.43 at lr 1e-3) is not reproduced: test moves within −2..+5 of frozen at lr 1e-4.
- **Learning is not demonstrated.**
  - No method, including supervised oracle demonstrations, significantly beats the frozen model in 12 steps × 8 prompts.
  - The bottleneck is model capacity and training budget on a 4-core CPU, not the objective.
  - One GRPO seed improved the free-form families (config 6→10/16); the other did not.
- **A second evaluation trap was found and closed.** Unrotated multiple-choice scoring reported significant "gains" (p≈0.007) that were letter-prior shifts.

## What would settle it (not run: needs more compute than the milestone allows)

- Run 100–300 steps per method, 3 seeds, on the free-form families. This is about 10–30 CPU-hours per run here.
- Or the same protocol on one GPU.
- The harness (`scripts/repair/run_rl_v2.sh`, `agent_rl_run.py`) is ready for it.
