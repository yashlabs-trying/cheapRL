# Statistical analysis

## Methods

Tool: `scripts/phase6/stats.py`. Outputs: `results/phase6/stats/*.json`.

- **Unit.** The per-task greedy outcome: the same 60 blind tasks for every model, so the data are paired.
- **Wilson 95% interval** for each pass rate.
- **Exact two-sided McNemar test** on discordant tasks (binomial, p = 0.5).
- **Category-stratified paired bootstrap** of Δ pass@1: 10,000 resamples, seed 0, tasks resampled within each category.
- **Template-cluster bootstrap** of Δ (added in Round 2, before blind): 10,000 resamples of whole templates.
  - Why: the 5 instances of a template share structure, so the outcomes are not independent. This is the **primary** interval.
  - Limitation: with only 12 blind templates it is coarse and wide.
- **Multiple comparisons.** Holm step-down correction over all 15 pairwise blind comparisons among the 6 local models.
- **pass@k.** Unbiased estimator from n = 4 samples per task at T = 1.0, plus a paired McNemar test on "any of 4 succeeded".

## Blind, greedy: all 15 pairs

| A → B | Pass A | Pass B | Wins | Losses | McNemar p | Holm-adjusted | Task bootstrap 95% | **Template bootstrap 95%** |
|---|---|---|---|---|---|---|---|---|
| base → SFT | 2 | 17 | 15 | 0 | 6.1e-5 | **9.2e-4 ✔** | [+0.200, +0.317] | **[+0.050, +0.483]** |
| V1 → SFT | 2 | 17 | 15 | 0 | 6.1e-5 | **9.2e-4 ✔** | [+0.200, +0.317] | [+0.050, +0.483] |
| V1-cont → SFT | 2 | 17 | 15 | 0 | 6.1e-5 | **9.2e-4 ✔** | [+0.200, +0.317] | [+0.050, +0.483] |
| base → V2-ord | 2 | 11 | 9 | 0 | 0.0039 | **0.047 ✔** | [+0.083, +0.233] | [0.000, +0.333] |
| V1 → V2-ord | 2 | 11 | 9 | 0 | 0.0039 | **0.047 ✔** | [+0.083, +0.233] | [0.000, +0.333] |
| V1-cont → V2-ord | 2 | 11 | 9 | 0 | 0.0039 | **0.047 ✔** | [+0.083, +0.233] | [0.000, +0.333] |
| base → V2 | 2 | 10 | 8 | 0 | 0.0078 | 0.070 | [+0.067, +0.200] | [0.000, +0.317] |
| V1 → V2 | 2 | 10 | 8 | 0 | 0.0078 | 0.070 | [+0.067, +0.200] | [0.000, +0.317] |
| V1-cont → V2 | 2 | 10 | 8 | 0 | 0.0078 | 0.070 | [+0.067, +0.200] | [0.000, +0.317] |
| SFT → V2 | 17 | 10 | 0 | 7 | 0.016 | 0.094 | [−0.183, −0.050] | [−0.300, 0.000] |
| SFT → V2-ord | 17 | 11 | 0 | 6 | 0.031 | 0.156 | [−0.167, −0.050] | [−0.267, 0.000] |
| base → V1 | 2 | 2 | 0 | 0 | 1.0 | 1.0 | [0, 0] | [0, 0] |
| base → V1-cont | 2 | 2 | 0 | 0 | 1.0 | 1.0 | [0, 0] | [0, 0] |
| V1 → V1-cont | 2 | 2 | 0 | 0 | 1.0 | 1.0 | [0, 0] | [0, 0] |
| V2 → V2-ord | 10 | 11 | 1 | 0 | 1.0 | 1.0 | [0.000, +0.050] | [0.000, +0.050] |

Holm-adjusted values are reported as the monotone step-down values. ✔ = rejected at family-wise α = 0.05.

**Wilson 95% intervals**

| Score | Interval | Models |
|---|---|---|
| 2/60 | 0.009–0.114 | base, V1, V1-cont |
| 10/60 | 0.093–0.280 | V2 |
| 11/60 | 0.106–0.299 | V2-ord |
| 17/60 | 0.185–0.408 | SFT |

## Interpretation

**1. One robust result.** SFT-only beats base, V1 and V1-continued:
- 15 wins and 0 losses;
- it survives the Holm correction;
- its template-cluster interval excludes zero, [+0.05, +0.48].

The gain spans 4 of 12 templates in 3 categories. Even so, it is **single-seed**, and the effective sample is 12 templates, not 60 tasks.

**2. Suggestive but not robust.** V2 and V2-ordinary beat base, entirely because of their SFT start.
- V2-ordinary survives Holm (adjusted 0.047). V2 does not (0.070).
- Both template-cluster intervals touch 0.

**3. Consistent in sign, not significant after correction.** GRPO after SFT *lowered* blind pass@1.
- SFT → V2: 0 wins, 7 losses, raw p = 0.016, Holm 0.094.
- SFT → V2-ord: 0 wins, 6 losses, raw p = 0.031, Holm 0.156.
- The template interval reaches 0, because the losses sit in 2 templates (C10 5/5, F9 2).
- The direction is the same in both RL runs. The observable mechanism, whole-file overwrite of `app.db`, is documented in FINAL_BLIND_BENCHMARK.md.

**4. No evidence of any effect.**
- Round 1 RL (base → V1) and extra RL (V1 → V1-cont) produced identical blind pass sets.
- Dynamic vs ordinary sampling (V2 → V2-ord): 1 discordant task.

**5. Round 1 diag result revisited.** On diag, V1 > base had McNemar p = 0.0625 and a template interval of [0.000, +0.250]. Blind did not replicate it (Δ = 0). The diag gain is best read as a template-specific effect: one template, E7.

## Dev vs blind: selection power

- On dev (30 tasks, 6 templates), every model scored 2–3/30, and every pairwise dev McNemar p was 1.0 (`results/phase6/stats/dev_greedy_pairwise.json`).
- The SFT-started models and the base-started models swapped tasks: they solved A6_edge_cases instead of B6_revert, with 2 wins and 2 losses. They did not gain any.
- **Dev could not detect the effect that blind later showed** (SFT +15 tasks), nor the RL regression after SFT.
- The SFT gains on blind sit in C (SQLite) and on A9/F9. On dev, the C template was C6_fix_view, where every model failed.
- **Lesson for future experiments.** A 6-template dev set is too small for selecting checkpoints of a 0.5B model. Even with 12 templates, the template-cluster intervals measured here are 0.30–0.43 wide.

## pass@k (blind, n = 4, T = 1.0)

| Model | pass@1 (sampled) | pass@2 | pass@4 | Tasks with ≥ 1 success |
|---|---|---|---|---|
| Base | 0.017 | 0.028 | 0.033 | 2 |
| SFT-only | 0.113 | 0.178 | 0.233 | 14 |
| V2 | 0.104 | 0.186 | 0.300 | 18 |

Paired McNemar tests on "any of 4 succeeded", Holm over the 3 comparisons:

| Comparison | Wins / losses | McNemar p | Holm | Template bootstrap 95% |
|---|---|---|---|---|
| base → V2 | 16 / 0 | 3.1e-5 | **9.2e-5** | [+0.083, +0.483] |
| base → SFT | 12 / 0 | 4.9e-4 | **9.8e-4** | [+0.050, +0.367] |
| SFT → V2 | 6 / 2 | 0.29 | 0.29 | [0.000, +0.150] |

**Reading.**
- **pass@k improved, not only pass@1.** Both trained models' pass@4 gains over base are robust: they survive Holm, and their template intervals exclude 0.
- **SFT vs V2 at pass@4 is not distinguishable.**
- **RL changed greedy and sampled behaviour differently.** V2 is worse greedy (Holm 0.094) and slightly, non-significantly, better at pass@4.
- k = 4 is small, so nothing here speaks to large-k coverage.

## What is not claimed

- **No claim about DeepSeek:** BLOCKED.
- **No claim of RL-driven improvement on blind.** No comparison in the study supports one.
- **No multi-seed claim.** Every training condition is a single seed.
