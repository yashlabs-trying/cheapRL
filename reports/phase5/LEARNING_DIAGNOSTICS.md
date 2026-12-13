# Learning diagnostics (Phase 5.7–5.8)

**Data:**
- `results/phase5/passk_dev_base.json`, from `scripts/phase5/passk_p5.py`.
- `results/phase5/learning/pilot_D_s0/steps.jsonl`.
- `results/phase5/e2e/*/steps.jsonl`.
- `results/phase5/math_p5.json`.

## 1. Where the learning signal is: base pass@k on dev

Setup: n = 8 samples per task at T = 1.0, max_new 256, unbiased pass@k estimator. This took 308 s.

| pass@1 | pass@2 | pass@4 | pass@8 | P(useful group), G = 4 | P(useful group), G = 8 |
|---|---|---|---|---|---|
| 0.225 | 0.323 | 0.412 | 0.500 | **0.356** | 0.500 |

| family | correct / samples | comment |
|---|---|---|
| repair | 21 / 48 | most of the GRPO signal |
| config | 13 / 48 | |
| codegen | 2 / 16 | |
| deps | **0 / 48** | never solved: no signal at any G |

Findings:
- 10 of 20 dev tasks are never solved in 8 samples, and 0 are always solved.
- **At G = 4, about 64% of groups are zero-variance**, meaning all four samples get the same reward. They produce no policy gradient: they are dropped when `kl_beta=0` (exact; MATHEMATICAL_REGRESSION) and kept with A = 0 when `kl_beta>0`.
- In training this showed up as 0–3 useful groups out of 4 per step. Two of the 20 pilot steps had no update at all.

## 2. Dynamic sampling vs pruning: compute per useful group

Model: plug-in per-task success rates from the pass@k run; resample a zero-variance group up to 2 more times (≤ 3 draws).

| strategy | P(useful) per task-step | draws per task-step | useful groups per draw |
|---|---|---|---|
| plain GRPO, G = 4 | 0.310 | 1.00 | **0.310** |
| dynamic sampling, ≤ 3 draws | 0.447 | 2.28 | 0.196 |
| prune tasks with 0 successes in a pass@8 screen (10 of 20), then plain | 0.62 on the remaining tasks | 1.00 (+ one-time screen of 2 draws per task) | **0.62** |

**The model was wrong where it mattered; the measurement decides.**

End-to-end measurement on the train split: same 4 steps × 4 prompts × G = 4, `kl_every=1`, 3 repeats each, rewards identical across repeats.

| | plain (`phase5_b4`) | dynamic sampling (`phase5_b4_dyn`) |
|---|---|---|
| useful groups (of 16) | 6 | **10** |
| generation draws | 4 | 12 |
| generated tokens | 3,218 | 5,808 (1.80×) |
| rollout s (median) | 255.8 | 327.1 (1.28×) |
| train wall s (median; CV) | 334.2 (7%) | 413.7 (1%) |
| **train wall per useful group** | 55.7 s | **41.4 s (1.35× better)** |

Why the model missed:
- Resampled batches decode faster per token: 17.8 vs 12.6 tok/s. Generation cost is therefore not proportional to draws.
- The fixed per-step costs (update, reference forward, sandbox round trip) are shared by more useful groups.
- The train split's difficulty profile also differs from dev's.

**Conclusion.**
- Dynamic sampling is a measured **signal-efficiency** gain on this workload: more gradient-bearing groups per CPU-second. That is not yet a learning gain: no multi-seed learning run (LEARNING_QUALIFICATION.md).
- Pruning never-solved tasks remains a complementary, untested lever. On dev, it would remove 10 of 20 tasks that can never yield signal.
- Default stays `dynamic_sampling=False` until a learning run justifies it, so that the GRPO definition stays plain.

## 3. Stability logging (every step, in `steps.jsonl`)

Logged fields:
- reward mean and variance; groups and useful groups; valid-completion rate; EOS rate; mean token entropy;
- KL to base (k3 estimator on sampled tokens, every `kl_every` steps);
- clip fraction; ratio max/min; gradient norm before clipping; parameter update norm;
- generated and trained tokens; draws; time per stage (rollout, verify, ref, loss, step).

Pilot condition D: seed 0, 20 steps × 4 prompts × G = 4, lr 2e-5, `kl_every=5`.

| signal | range over 20 steps | reading |
|---|---|---|
| KL to base (k3) | 0 → 0.0011 (step 11) → 0.0015 (step 16) | small, slowly growing: no drift |
| token entropy | 0.18–0.89, no monotone trend | no entropy collapse |
| gradient norm (pre-clip) | 0.48–1.85; clip at 1.0 active on 4 steps | finite throughout |
| update norm | 0.0125 → 0.0069 (monotone decline as Adam's second moment grows) | stable |
| ratio max / clip fraction | 1.0000x / 0 | expected: one update per batch, so behaviour = current policy (TRL's default `num_iterations=1` is the same) |
| EOS rate | 0.62–1.0 | no runaway lengths |
| useful groups | 0–3 of 4; 2 steps had none | the signal scarcity predicted by §1 |
| reward mean (train prompts, new prompts each step) | steps 1–10: 0.219; steps 11–20: 0.356 | **not evidence of learning**: different prompts each step, one seed |

New guards (FAILURE_ATLAS A4–A7):
- a non-finite reward or gradient stops the step before any weight change;
- checkpoints are atomic and load with `weights_only`.

## 4. Mathematical semantics that affect learning

- **Std convention.** cheapRL uses the population std; TRL and veRL use the Bessel-corrected sample std. The difference is a constant √((n−1)/n) per group size: a learning-rate rescale, exactly. `sample_std=True` matches TRL.
- **Zero-variance groups under KL.** Dropping them is exact only when β = 0, where the rescale N_kept/N_all applies. At β = 0.04 dropping changes the gradient by 1.4e-2 (relative), because those groups still carry the KL term. cheapRL keeps them when β > 0, which is exact.
- **TRL's bias-corrected KL estimator** differs from the k3 penalty by 4.4e-3 (gradient relative). This is a documented convention difference, not an error.
