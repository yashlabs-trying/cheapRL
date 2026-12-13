# Learning qualification (Phase 5.15)

## Verdict: **PARTIAL / BLOCKED.** No learning-superiority claim is made.

The spec requires conditions A–G, at least 3 seeds for any superiority claim, and sealed tasks evaluated only at predeclared checkpoints. It also says: *"If the machine cannot support meaningful learning experiments, report learning qualification as BLOCKED or PARTIAL rather than substituting a tiny meaningless run."*

## Why the full protocol is blocked on this machine

Measured step cost: Phase 5, 4 prompts × G = 4, max_new 128. Train wall is 65–85 s per step; the pilot median was 60 s. One greedy dev evaluation (20 tasks) takes 160–170 s.

| condition | what it needs | estimated serial compute for 3 seeds × 100 steps (+ 5 dev evals and 1 sealed/blind eval each) |
|---|---|---|
| A base | evals only | ≈ 0.2 h |
| B TRL matched | TRL is 2.4× slower per step | ≈ 17 h |
| C Phase 4 cheapRL | 1.28× slower | ≈ 9 h |
| D Phase 5 | | ≈ 7 h |
| E Phase 5 + dynamic sampling | ≈ 2.3× generation (A9) | ≈ 13 h |
| F SFT | **demonstrations do not exist.** Making them needs a stronger teacher model (paid API forbidden; a larger local model would not fit beside training) or hand-written solutions | blocked by data |
| G SFT → GRPO | needs F | blocked by data |
| **total** | | **≈ 46 h serial**, excluding F and G |

Heavyweight conditions must not run concurrently (spec), and free RAM fluctuated between 1.7 and 7 GB because of the user's other work, so this budget is infeasible in this qualification window. 100 steps is itself small: 400 prompts, or 3.3 epochs of the 120-task train split.

## What was run instead (PARTIAL, labelled as such)

**Predeclared stability pilot, condition D only.**
- Seed 0; 20 steps × 4 prompts × G = 4; lr 2e-5; `kl_every=5`.
- Predeclared evaluation: **dev only, once, at step 20.** Sealed and blind were **not** touched by the pilot.

| evaluation | base | pilot step 20 |
|---|---|---|
| dev greedy pass@1 (20 tasks) | 0.30 (6 / 20) | 0.35 (7 / 20) |
| tasks gained / lost | — | +1 (dev-004, repair) / −0 |
| by family | codegen 1/2, config 3/6, deps 0/6, repair 2/6 | codegen 1/2, config 3/6, deps 0/6, repair 3/6 |

**Statistics.**
- There is one discordant task: exact McNemar p = 1.0.
- With n = 20, one seed and one checkpoint, **this is consistent with no change.**
- The pilot shows that the trainer runs stably for 20 steps (LEARNING_DIAGNOSTICS §3). It does **not** show that the model improves.

**Base-model reference numbers, for any future run:**
- dev greedy 0.30;
- dev pass@k at T = 1: 0.225 / 0.323 / 0.412 / 0.500 for k = 1 / 2 / 4 / 8;
- blind (30 new tasks, sealed manifest `957f11b4…`): 7 / 29 = 0.241, and abstention failed on `b-ood-05`;
- Phase 4 sealed: 0.10.

## Answers the spec asks for

| question | answer |
|---|---|
| Does the model actually improve? | **UNTESTED**: no multi-seed run; single-seed pilot +1 task on dev, not significant |
| Equal quality at ≥ 30% less compute? | **UNTESTED** |
| Track 1 (implementation efficiency) | measured: 1.28× vs Phase 4, 2.44× vs TRL for identical work (END_TO_END_COMPARISON) |
| Track 2 (learning efficiency) | **BLOCKED** |

## Protocol for the run this machine could not do (ready to execute)

- **Runner.** `scripts/phase5/qualify_p5.py` (resumable) plus `e2e_p5.py --seed {0,1,2} --steps 100 --prompts_per_step 4`.
- **Evaluations.** Dev at steps 0, 25, 50, 75, 100; sealed and blind **once** at step 100 for each condition and seed.
- **Primary metric.** Dev pass@1 area under the curve versus train CPU-seconds, with 3 seeds.
- **Decision rule.** Superiority needs a paired bootstrap 95% CI that excludes 0 on sealed + blind.
- **Before the run.** Apply the pruning screen from LEARNING_DIAGNOSTICS §2 to the train split only, as a separate, declared condition.
- **Data rule.** Sealed and blind tasks are never used for selection.
