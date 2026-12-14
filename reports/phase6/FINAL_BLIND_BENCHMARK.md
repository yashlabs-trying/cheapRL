# Final blind benchmark (spec §25)

## Unsealing protocol

**Integrity checks before unsealing**
- The blind set (60 tasks, 12 templates × 5, never generated into any prompt, training pool or eval before this point) was re-hashed: `1a6fc26eaec33b11efe54399cc5532ffbb4df563f1aa5ff71406fd976911bd28`. This **matches** the manifest frozen on 2026-12-13.
- No eval config, eval row, training log or sample file referenced a blind task id before unsealing (grep over `results/phase6/eval` and `results/phase6/train`).

**Frozen before unsealing**
- Every model, checkpoint choice and training decision was frozen and committed (`64aafc4`) before the first blind generation.
- Checkpoints were selected on dev only.
- No training, re-selection or harness change happened after any blind result was seen.

**Protocol**
- Greedy decoding (k = 1, T = 0), max_new 384.
- The same frozen harness, system prompt and verifier for every model.
- Track A one-shot.
- pass@4 at T = 1.0 for base, SFT-only and V2 (pass@k section below).

**Blind templates (all unseen in train, dev and diag)**

| Level | Templates |
|---|---|
| L1 | A9_boolean, B9_rename_branch, C9_dedupe, D9_toml_types, E9_path_args |
| L2 | F9_json_reload |
| L3 | A10_api_contract, B10_squash, C10_rename_column, D10_split_config, E10_plugin_paths, F10_tag_hotfix |

## Greedy pass@1

| Model | Pass@1 | Wilson 95% | A | B | C | D | E | F | L1/L2/L3 | Invalid | Truncated | Mean gen tokens | CPU s | Wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base | 2/60 = 0.033 | 0.009–0.114 | 2 | 0 | 0 | 0 | 0 | 0 | 2/0/0 | 1.7% | 33.3% | 217 | 5,231 | 1,737 |
| V1 (Round 1 GRPO) | 2/60 = 0.033 | 0.009–0.114 | 2 | 0 | 0 | 0 | 0 | 0 | 2/0/0 | 1.7% | 33.3% | 248 | 5,506 | 1,905 |
| V1-continued (+25 steps) | 2/60 = 0.033 | 0.009–0.114 | 2 | 0 | 0 | 0 | 0 | 0 | 2/0/0 | 3.3% | 30.0% | 232 | 5,327 | 1,629 |
| **SFT-only** | **17/60 = 0.283** | 0.185–0.408 | 4 | 0 | **10** | 0 | 0 | 3 | 9/3/5 | 0% | 0% | 71 | 2,392 | 733 |
| V2 (SFT + dynamic GRPO) | 10/60 = 0.167 | 0.093–0.280 | 4 | 0 | 5 | 0 | 0 | 1 | 9/1/0 | 0% | 0% | 78 | 2,231 | 938 |
| V2-ordinary (SFT + GRPO) | 11/60 = 0.183 | 0.106–0.299 | 4 | 0 | 5 | 0 | 0 | 2 | 9/2/0 | 0% | 0% | 76 | 2,123 | 806 |
| DeepSeek | **BLOCKED** | — | | | | | | | | | | | | |

Category columns count passes out of 10. Wilson intervals assume independent tasks, which is optimistic; see STATISTICAL_ANALYSIS.md.

**Per template (passes out of 5)**

| Template | Base | V1 | V1-cont | SFT | V2 | V2-ord |
|---|---|---|---|---|---|---|
| A9_boolean | 2 | 2 | 2 | 4 | 4 | 4 |
| C9_dedupe | 0 | 0 | 0 | 5 | 5 | 5 |
| C10_rename_column (L3) | 0 | 0 | 0 | **5** | **0** | **0** |
| F9_json_reload | 0 | 0 | 0 | 3 | 1 | 2 |
| the other 8 templates | 0 | 0 | 0 | 0 | 0 | 0 |

**Real operations per valid action (mean; on successes)**

| Model | All valid actions | Successes |
|---|---|---|
| Base | 6.19 | 2.0 |
| V1 | 5.54 | 2.0 |
| V1-continued | 4.02 | 2.0 |
| SFT | 2.17 | 1.59 |
| V2 | 2.42 | 1.60 |
| V2-ordinary | 2.37 | 1.73 |

Track A is one-shot, so retries are 0 and recovery is not applicable.

## Main findings (single seed, preliminary)

**1. Only the supervised warm start produced a measurable improvement on genuinely blind tasks.** SFT-only went from 2/60 to 17/60: 15 wins, 0 losses, exact McNemar p = 6.1e-5. The template-cluster bootstrap 95% CI for Δ is [+0.05, +0.48].

**2. Round 1 RL produced no blind improvement.**
- V1 and V1-continued both solve exactly base's two tasks (A9_boolean-01/03).
- V1's diag gain (E7_stdlib_shadow) did not carry over to any blind template.
- 25 further GRPO steps (1.6 h) changed nothing.

**3. GRPO on top of SFT made the model worse on blind.**
- V2 lost 7 tasks against SFT-only and won none (p = 0.016): all 5 of C10_rename_column and 2 of F9_json_reload. V2-ordinary lost 6 and won none (p = 0.031).
- On the template-cluster bootstrap the intervals reach 0 (V2 − SFT: [−0.30, 0.00]). The sign is consistent, but the effect sits on 2 templates.
- **What changed, observably:**
  - On C10, SFT emits an inline `python3 - <<…` sqlite3 script that runs `ALTER TABLE … RENAME COLUMN`.
  - V2 and V2-ordinary instead write the SQL *text* into `app.db` with `cat > 'app.db' <<…`. That overwrites the database file, and the verifier reports "file is not a database".
  - Across all 60 blind answers, inline-python actions fell from 10 (SFT) to 5 (V2), and `cat > *.db` rose from 0 to 5.
  - In V2's training records, 18 of the 23 recorded successes used a `cat >` whole-file heredoc, and none used an inline-python script.
- The data are consistent with RL reinforcing the action form that was most often rewarded on train (whole-file rewrite) and applying it where it is destructive. Entropy collapsed from 0.24 to 0.10 during V2 training. This is an observation about the outputs, not an inference about internal reasoning.

**4. Dynamic vs ordinary sampling made no difference on blind.**
- V2 scores 10 and V2-ordinary 11 (1 discordant task, p = 1.0). Their greedy outputs are identical on 53/60 tasks.
- Ordinary sampling reached that result with 39% of the GRPO wall time.

**5. The failure profile changed completely with SFT.**

| Model | F5 | F9 | F1 | F6 | F13 | F4 |
|---|---|---|---|---|---|---|
| Base (58 failures) | 19 | 16 | 13 | 6 | 4 | 0 |
| SFT (43 failures) | 0 | 0 | **31** | **12** | 0 | 0 |
| V2 (50 failures) | 0 | 0 | 36 | 14 | 0 | 0 |

- Repetition and token-limit failures, environment misreading and format failures disappear.
- What remains is wrong solutions (F1) and wrong commands (F6). All 10 B (git) failures are F6: a git command errors out.

**6. Where the transfer happened: unseen templates that share an idiom with training. Structurally new skills: none.**
- Every blind template is unseen, but the solved ones have close training relatives:

| Blind template | Training relative | Shared idiom |
|---|---|---|
| C9_dedupe | C3_unique | Identical `DELETE … WHERE id NOT IN (SELECT MIN(id) … GROUP BY …)`, with a composite key instead of one column |
| C10_rename_column | C4_split_column (and others) | The inline-python sqlite3 `executescript` form with `ALTER TABLE` |
| A9_boolean | Train A templates (same generator family) | — |
| F9_json_reload | D1_json_syntax | Fixing JSON |

- B (git), D (config), E (dependencies), A10 and F10 stay at 0 for every model.

**7. Cost.** The SFT-started models are about 2.3× cheaper per evaluation in CPU time (2.1–2.4k s vs 5.2–5.5k s) because they emit about 75 tokens instead of 220–250.

## pass@k (blind, n = 4 samples per task, T = 1.0, max_new 384; unbiased estimator)

| Model | Sampled pass@1 | pass@2 | **pass@4** | Tasks solved by ≥ 1 of 4 | Greedy pass@1 (for comparison) | Invalid | Truncated | Mean gen tokens |
|---|---|---|---|---|---|---|---|---|
| Base | 0.017 | 0.028 | **0.033** | 2 (A9_boolean-01/03, the same two as greedy) | 0.033 | 19.2% | 13.3% | 181 |
| SFT-only | 0.113 | 0.178 | **0.233** | 14 | 0.283 | 0.4% | 0.4% | 74 |
| V2 | 0.104 | 0.186 | **0.300** | 18 | 0.167 | 0.4% | 0.4% | 87 |
| V1 | UNTESTED (not sampled) | | | | 0.033 | | | |

**Paired "any of 4 succeeded" comparisons** (`stats.py --anyk`, `results/phase6/stats/blind_pass4_pairwise.json`; Holm over these 3):

| A → B | A | B | Wins | Losses | McNemar p | Holm | Template bootstrap 95% |
|---|---|---|---|---|---|---|---|
| base → V2 | 2 | 18 | 16 | 0 | 3.1e-5 | **9.2e-5 ✔** | [+0.083, +0.483] |
| base → SFT | 2 | 14 | 12 | 0 | 4.9e-4 | **9.8e-4 ✔** | [+0.050, +0.367] |
| SFT → V2 | 14 | 18 | 6 | 2 | 0.29 | 0.29 | [0.000, +0.150] |

**What pass@4 shows**

1. **Base's coverage did not grow with sampling.**
   - 4 samples at T = 1 solved exactly the 2 tasks greedy solved.
   - 19% of samples had no executable action, and 13% were truncated.
2. **Both trained models exceed base's measured coverage.**
   - At k = 4 they solve 12 (SFT) and 16 (V2) tasks that base never solved in 5 attempts (1 greedy + 4 sampled).
   - So the gains are **not only a sharpening of pass@1**: at this k, the trained models reach tasks outside base's observed coverage.
   - This does not test Yue et al.'s large-k claim (k ≫ 4). It shows only that base's coverage at small k was the binding limit.
3. **RL after SFT: greedy got worse, sampling did not.**
   - V2's pass@4 (0.300) is slightly above SFT's (0.233): 6 wins, 2 losses, p = 0.29, not significant.
   - V2 still solves C10_rename_column when sampling (5/20 samples), although its greedy answer fails 5/5.
   - The observable picture: RL moved V2's *mode* onto a destructive action form on C10, while the correct form stayed in its sampling distribution. RL did not remove the capability; it changed which action is most likely.
4. **SFT-only is best when decoded greedily.** Its greedy pass@1 (0.283) is above its own pass@4 at T = 1 (0.233), so for this model temperature-1 sampling costs more than 4 tries recover.

## DeepSeek

**BLOCKED.** No authorized endpoint or key was available at any point, so no DeepSeek blind number exists and none is estimated. No claim of superiority or inferiority over DeepSeek is made.
