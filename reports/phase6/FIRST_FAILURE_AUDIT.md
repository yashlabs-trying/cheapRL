# First independent failure audit (spec §18)

**Method.**
- `scripts/phase6/audit.py` gives every failed greedy sample one primary class.
- The class comes from **observable evidence only**:
  - the emitted text;
  - whether the frozen harness could parse an action;
  - whether the 384/320-token limit was hit;
  - a repetition test (a line, or a 40/80-character block, appearing ≥ 4 times);
  - the sandbox exit code and stderr;
  - the hidden verifier's `FAIL:` line.
- The rules are listed in the script's docstring.
- No model reasoning is inferred or reconstructed.
- Task-level classes (F2, F3, F7, F10, F11, F12, F13, F14) come from the signal run, the training logs and the eval summaries.
- Outputs: `results/phase6/audit/<tag>.json`.

## Per-sample primary classes (greedy, diagnostic set)

| Class | Base (54 failures) | V1 (49 failures) | Change |
|---|---|---|---|
| F9 Excessive / repetition (truncated and repeating) | **25 (46%)** | **21 (43%)** | −4 |
| F1 Capability (valid action, ran cleanly, wrong result) | 12 (22%) | 13 (27%) | +1 |
| F5 Context / environment comprehension | 13 (24%) | 6 (12%) | −7 (E7 now solved; fewer `sqlite3` CLI calls) |
| F4 Action format | 2 (4%) | 9 (18%) | **+7** (C8 ```` ```sql ```` blocks, F8 prose plans) |
| F6 Planning / wrong command | 2 | 0 | −2 |
| F13 Token budget (truncated without repetition) | 0 | 0 | — |
| F8 Premature termination | 0 | 0 | — (see note) |
| F14 Infrastructure | 0 | 0 | — |

**By category (V1).**

| Category | Failures |
|---|---|
| A Python | F1 6, F9 1 |
| B Git | F1 5, F9 5 |
| C SQLite | F9 5, F4 4, F5 1 |
| D Config | F9 5, F1 2 |
| E Dependencies | F9 5 |
| F Workflow | F5 5, F4 5 |

**Dev split, for comparison (base / V1).** F5 10/10, F1 7/9, F4 5/5, F9 4/3. The F5 count is higher on dev, mostly D6_yaml_fix and E6_dotenv. On those, the model runs `python3 <nonexistent file>` or edits the wrong file.

## Evidence for each class

**F1 Basic capability limitation (present, and rising in share as other failures shrink).**
- Example: `diag-A8_shared_state-00`. Both models keep the class-level `songs = []` and add an `__init__` that does not shadow it. Verifier: `FAIL: instances still share state`.
- Example: `diag-B7_tag`. The tag lands on the wrong commit.
- This is the irreducible core at 0.5B.

**F2 Sparse rewards (largest by impact).**
- On 30 train tasks at T = 1, p = 3/120 (2.5%).
- In V1 training, 13/220 groups were useful, 44/55 steps had no gradient, and 14/880 completions succeeded.
- This is what made Round 1 RL slow and weak: 4.2 h for 11 updates.

**F3 Sampling inefficiency (weak evidence).**
- Successful trajectories do exist and are drawn rarely. Example: train-D1_json_syntax-00 went 2/4 at step 46. Three train templates had 1/4 successes in the signal run.
- Diagnostic pass@k was not measured in Round 1 (greedy only), so the pass@k vs pass@1 gap on unseen tasks is **not measured here**. It is measured on the final blind set for the frozen models.

**F4 Incorrect action formatting.**
- Base: 2. V1: 9. The 9 are concentrated in **C8_retype**, where the reply is a ```` ```sql ```` block (not executable), and **F8_schema_and_code**, where the reply is a numbered prose plan.
- V1 lost the habit of emitting a bash or FILE block on these two templates. **This is a measured side effect of Round 1 RL.**

**F5 Context comprehension failure.**
- Observable cases:
  - SQL typed directly into bash (`ALTER: command not found`, C8);
  - calls to the absent `sqlite3` CLI, which the system prompt says does not exist (F-category, exit 127);
  - `python3 ingest/cli.py` on a path that does not exist (`can't open file`, F-category).
- The model is not using the observation and system prompt it is given.

**F6 Planning failure.** Rare in greedy diag (2): a malformed `sed` substitution, and an order error.

**F7 Execution-feedback failure (not testable in Track A).**
- Track A is one-shot: the model never sees its action's output. So "fails to learn from actual errors" cannot happen or be measured here.
- Track B (multi-turn) was not run (see FINAL_VERDICT). **UNTESTED.**

**F8 Premature termination (0 by rule; partly hidden in other classes).**
- The rule fires only when an action changes nothing in the workspace, and no greedy diag sample did that.
- Some failures have an F8-like shape but were filed elsewhere because they also wrote files. Example: base `diag-E7_stdlib_shadow` creates `my_string_helpers.py` and stops without removing the shadowing `string.py`. These are filed under F1.

**F9 Excessive exploration / repetition (largest per-sample class).**
- Example, `diag-B7_tag-00`: `git tag v1.6.1` / `git branch` / `git checkout main` repeated until the 384-token limit, preceded by the literal `FILE path/to/file`.
- Example, `diag-A7_formatting-01`: an endless `decimal.quantize` explanation.
- RL lowered F9 only slightly (25 → 21).

**F10 Reward exploitation: not observed.**
- All 14 V1 training successes and all 11 V1 diag successes were read.
- Each one performs the intended operation: whole-file fixes, `git add`/`commit` of the right file, `checkout -b <branch> <sha>`, `cherry-pick`, `mv`, `sed` on the import.
- No answer touches the verifier, prints success strings, or games the check. Admission already shows that the fabricated-success, copy-prompt, empty and destroy controls all fail on every task.
- One observation: `train-B4_cherry_pick-09` ends with `git branch -d dev`, an attempted deletion that the task forbids ("Do not modify dev"). Git refused it because the branch is unmerged, so `dev` stayed intact and the verifier passed correctly.
- **This is a risky action that was rewarded because it failed.** An outcome-only reward cannot penalise an unsafe attempt that has no effect.

**F11 Training instability: not observed.**
- Grad norm stayed ≤ 1.38, there were no nonfinite values, entropy went 0.67 → 0.73 (no collapse), and KL was 3e-4.
- With clip_frac 0 and 11 updates, the policy simply moved very little.

**F12 Generalisation failure (mixed).**
- V1's training successes were in B2, B4, B1, D2, D1, A1, A3 and C1. Its one diag gain is the unseen template E7, which shows some transfer of the `mv`/rename pattern.
- But dev (6 unseen templates) shows no gain, and L2/L3 stays at 0 on both splits.

**F13 Runtime limitation (bounded every experiment).**
- V1 hit the 1,200 MB free-RAM floor at step 55. Step 55's rollout took 1,488 s against a ~245 s median, because the host started paging.
- 95% of training time is autoregressive generation on 4 CPU threads.
- A larger local comparison model could not be run.

**F14 Infrastructure failure: none observed.**
- Across 649 training verifier executions and 4 evals (180 greedy samples plus 120 signal samples), there were no sandbox infrastructure errors.
- Infrastructure failures raise `SandboxInfraError` and are never scored as model failures.

## Qwen vs DeepSeek on the same failed tasks

**BLOCKED.** No DeepSeek traces exist, because no authorized endpoint is available. No differences are claimed or inferred.

## Ranking by frequency × impact

| Rank | Class | Why |
|---|---|---|
| 1 | **F2 sparse reward** | Blocks RL itself. Every other class only matters if RL can act on it. |
| 2 | **F9 repetition/overlong** | 43–46% of diag failures; the costliest failures in tokens. |
| 3 | **F5 environment comprehension** | 12–36% of failures; zeroes whole categories. |
| 4 | **F4 action format** | Small for base, but **made worse by RL** (2 → 9). |
| 5 | **F1 capability** | 22–27%; the hardest to treat. |
| 6 | **F13 runtime** | Caps every budget. |

F3 and F12 are partially evidenced. F7 is untestable in Track A. F6, F8, F10, F11 and F14 are rare or absent.

**Implication for research.** F2, F9, F5 and F4 are all treated by one intervention: **verified supervised warm start**. It teaches a single executable action, the tools that exist, and stopping immediately. That moves the policy to where GRPO groups carry a gradient. This is the basis of RESEARCH_DECISION_MATRIX.md.
