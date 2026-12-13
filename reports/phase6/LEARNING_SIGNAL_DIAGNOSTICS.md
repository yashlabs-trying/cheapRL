# LEARNING SIGNAL DIAGNOSTICS — base Qwen2.5-Coder-0.5B on train tasks

## Setup
- **Tasks:** 30 train tasks, instance `-00` of every train template. Only train tasks are used here.
- **Sampling:** k = 4 samples per task at the GRPO training settings (T = 1.0, max_new = 320).
- **Data:** `results/phase6/eval/base_coder_signal_k4/` (`rows.jsonl`, `summary.json`, `signal.json`).
- **Script:** `scripts/phase6/signal_report.py`.

A GRPO group of size G gives a gradient only if its rewards are not all equal. For a task with success rate p, the
probability of a "useful" group is `1 - p^G - (1-p)^G`.

## Results
| metric | value |
|---|---|
| mean success rate p | **0.025** (3 / 120 samples) |
| tasks with ≥ 1 success | 3 / 30 |
| tasks with all 4 successes | 0 / 30 |
| tasks in the difficulty window (0 < p < 1) | 3 / 30 |
| **expected useful-group rate at G = 4** | **6.8%** |
| invalid actions at T = 1.0 | 23.3% |
| truncated at 320 tokens | 20.0% |
| mean generated tokens | 164 |
| wall time (120 samples) | 2,528 s (21 s / sample, generation-bound) |

### By category
| A Python | B Git | C SQLite | D Config | E Deps | F Workflows |
|---|---|---|---|---|---|
| p 0.15 (3 / 5 tasks hit) | 0 | 0 | 0 | 0 | 0 |

### Where the successes are
- All three successes are in Python templates: A1 off-by-one, A3 import rename and A4 transform, each 1 / 4.
- Level 1: 1 / 10 tasks hit. Level 2: 2 / 13. Level 3: 0 / 7.
- Invalid-action rates are highest on Git (35%) and SQLite (30%). E2 vendored path reaches 75% invalid.

## What this predicts for GRPO (Round 1)
- **Most steps will have nothing to learn from.** With 4 prompts per step and a 6.8% useful-group rate, a step has
  on average about 0.27 useful groups. Roughly 76% of steps will contain no useful group, and so produce no update.
- **The updates that do happen come almost only from category A.** Categories B–F give no reward variance at all at
  this pass rate.
- **Budget.** A step costs about 330 s of rollout, so the 5.5-hour V1 budget buys about 55 steps, of which about 13
  have a non-zero gradient.
- **Expected outcome.** V1 is therefore expected to change behaviour only slightly, and mostly on Python edits.
  Whether it reduces repetition and invalid actions is the main thing to look for.

## Implications recorded before Round 1 results (not yet acted on)
These are hypotheses for the failure audit. They are not Round 2 decisions.
1. **Sparse signal is the binding constraint**, not compute per step. This motivates two options:
   - Filtering the training pool to the difficulty window, as in DAPO dynamic sampling or the Cai et al. curriculum.
   - Raising the base rate first with supervised data. Every train task has a validated reference solution, which
     could become a demonstration in the harness action format. That gives an SFT cold start, as in DeepSeek-R1.
2. **Truncation and invalid actions (20–23%) are direct reward losses.** Overlong filtering or shaping, as in DAPO,
   addresses part of this.
3. **Categories B–F give no gradient at all at base.** RL alone cannot teach a category with zero successes, which
   is consistent with Yue et al.'s "bounded by base coverage" finding.
