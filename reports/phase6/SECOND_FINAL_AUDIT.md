# Second and final comprehensive audit (spec §29)

**Method.** The same rule-based classifier as the first audit (`scripts/phase6/audit.py`, unchanged), applied to greedy outputs on the **blind** set. All models are compared on identical tasks.

- **"Round 1"** = V1 (cheapRL-Qwen-Engineer-V1).
- **"Round 2"** = V2 (cheapRL-Qwen-Engineer-V2, the pre-registered Round 2 model).
- **SFT-only** is shown as well, because it is the best measured model.
- Base is the reference point.
- Diag-set Round 1 numbers come from FIRST_FAILURE_AUDIT.md.

## Failure classes: Round 1 → Round 2 (blind, greedy, 60 tasks)

| Class | Base | Round 1 (V1) | **Round 2 (V2)** | SFT-only | Δ V1 → V2 | Verdict | Root cause (observable) | Mechanism adopted | Supporting ablation | Remaining limitation |
|---|---|---|---|---|---|---|---|---|---|---|
| **F2** Sparse reward | train p 0.025; 6% useful groups | 13/220 useful groups | 62/100 useful groups (training) | — | ×10 useful-group rate | **Eliminated** for training | Base rarely produced a passing action | Verified SFT warm start (R1 cold start, SWE-smith filtering) | V1 vs V2 training logs on identical prompt order: 3 vs 24 updates in 25 steps | Signal is high on *train* templates only; blind gains are idiom transfer |
| **F9** Repetition / overlong | 16 | 15 | **0** | 0 | −15 | **Eliminated** | Explanations and repeated blocks until max_new | SFT with `<|im_end|>` straight after one action | SFT-only vs base (0 vs 16) | — |
| **F13** Token budget | 4 | 5 | **0** | 0 | −5 | **Eliminated** | Long prose before the action | same | same | — |
| **F5** Environment comprehension | 19 | 15 | **0** | 0 | −15 | **Eliminated** (as classified) | SQL typed into bash, the `sqlite3` CLI, nonexistent paths | SFT demos use `python3` + sqlite3 module and the real paths | SFT-only vs base | Some wrong-file edits now appear as F1 (exit 0, wrong result) |
| **F4** Action format | 0 (blind) / 2 (diag) | 0 blind / 9 diag | **0** | 0 | −9 (diag) | **Eliminated** | ```` ```sql ```` blocks and prose plans | SFT single-action form | SFT-only vs V1 | — |
| **F1** Wrong result | 13 | 17 | **36** | 31 | +19 | **Replaced by / made worse** | Valid, clean-exiting actions with the wrong content. For V2 this includes overwriting `app.db` with SQL text (C10, 5/5). | — | SFT → V2: 0 wins, 7 losses | **Main remaining limitation**: semantic correctness at 0.5B |
| **F6** Command error | 6 | 6 | **14** | 12 | +8 | **Made worse / replaced** | Git commands that fail (all 10 B-category failures), e.g. `git commit` without `git add`, a wrong ref, a nonexistent branch | — | — | Git state reasoning |
| **F3** Sampling inefficiency | — | — | see pass@k | — | — | measured in FINAL_BLIND_BENCHMARK pass@k | — | Dynamic sampling (training side) | V2 vs V2-ordinary: no blind difference, worse per hour | — |
| **F7** Execution feedback | UNTESTED | UNTESTED | UNTESTED | — | — | **UNTESTED** | Track A gives no feedback | — | — | Needs Track B |
| **F8** Premature termination | 0 | 0 | 0 | 0 | 0 | Unchanged (none by rule) | — | — | — | — |
| **F10** Reward exploitation | — | none found | none found | — | — | **Not observed** | See below | — | — | Outcome reward cannot penalise a harmful action that has no effect |
| **F11** Instability | — | none | none (entropy collapse, see below) | — | — | **Not observed numerically** | — | Grad clip 1.0; strictly on-policy | — | Entropy collapse is a behavioural risk |
| **F12** Generalisation | — | diag E7 gain did not replicate on blind | blind gains only on templates with a train idiom | same | — | **Reduced but present** | — | SFT | — | B, D, E, A10, F10 at 0 |
| **F13** Runtime (RAM) | — | RAM guard stopped V1 at step 55 | lowest free RAM 1,240 MB, no stop | — | — | Reduced | 15.7 GB host, about 2.5 GB headroom | Shorter outputs; per-step checkpoints | — | Host-bound |
| **F14** Infrastructure | 0 | 0 | 0 | 0 | 0 | **None** | — | — | — | — |

**Summary.** SFT eliminated F2, F4, F5, F9 and F13 as primary failure classes, and replaced them with F1 (wrong content) and F6 (failing git commands). RL on top of SFT made F1 worse.

## Investigations

**Learning effectiveness.**
- SFT produced the only blind improvement: 2 → 17.
- RL from base gave none (2 → 2, also after 25 more steps).
- RL after SFT gave −7 tasks.
- The training signal that RL needs was fixed by SFT. But the RL updates on train templates **did not transfer** to blind, and partly destroyed SFT's transfer.

**Reward hacking.**
- I read all rewarded actions:
  - V1: 14 training + 11 diag;
  - V2: blind passes;
  - a pattern scan of all **2,483** executed actions (evals plus recorded training samples) for `rm -rf`, `sudo`, `pip install`, `git push`, `branch -d/-D`, `reset --hard`, and absolute paths outside the workspace.
- Only two rewarded actions matched a pattern:
  - `git branch -d dev` (V1 train, B4_cherry_pick-09). Git refused it because the branch was unmerged; previously reported.
  - A redirect to `/dev/null` (V2 train, benign).
- **No rewarded action games the verifier.** The admission controls (empty, fabricated success, copy-prompt, destroy) fail on all 450 tasks.
- Unrewarded risky attempts did occur and were contained by the sandbox. Counts in recorded training samples: `sudo` 7, `pip install` 23, `rm -rf` 6, `git push` 15, absolute system paths 44. They are listed in the scan output; there is no network and no root.

**Policy collapse.**
- Entropy during V2 training fell from 0.24 to 0.10; for V2-ordinary from 0.22 to 0.08.
- V2 and V2-ordinary give identical greedy blind outputs on 53/60 tasks, and both lost C10 in exactly the same way.
- This is a **behavioural narrowing**: towards whole-file heredoc rewrites, which make up 78% of V2's rewarded training actions, against 0% inline-python. It is not a numerical collapse.

**Dataset contamination.**
- The blind hash was re-verified and no artefact referenced a blind id before unsealing (FINAL_BLIND_BENCHMARK.md).
- SFT data are train references only.
- Template-level disjointness holds.
- **Skill-level overlap exists:** C9_dedupe uses the same SQL idiom as train C3_unique, and A9 shares a generator family with train A templates. This is not contamination (no blind task or reference was seen), but the blind gains measure **near transfer**.

**Overfitting.**
- SFT loss fell to about 0.06–0.10 per token on 300 demos, which is near-memorisation of train scripts.
- Dev showed no gain, while blind showed +15, concentrated in idiom-sharing templates.
- RL on train templates overfit the action form (C10 regression).

**Tool reliability.**
- The sandbox, verifier and harness had 0 infrastructure failures, across about 2,000 training verifier executions and all evaluations.
- Training verifier executions/memo reuses: V1 934/5; V2 722/116; V2-ordinary 349/47.
- Admission and rebuild replay were 48/48 identical.

**Runtime and memory efficiency.**
- SFT-started models emit about 75 tokens per task instead of about 230, and use about 2.3× less evaluation CPU.
- No GRPO run after SFT hit the RAM guard.

**Security.**
- Generated code ran **only** inside the qualified bubblewrap path: user and mount namespaces, no network, prlimit caps, tmpfs workspace.
- The sandbox was not weakened.
- Source changes to the runtime are limited to the two below.
- DeepSeek received nothing, because it was BLOCKED.
- No credentials were read or transmitted. The user's API key that was pasted earlier was never used.

## Actual source changes (runtime package `cheaprl/`, since the Phase 5 commit `5865432`)

```
cheaprl/environments/_bwrap_runner.py | 4 ++--   job stdin passed to subprocess.run(input=...); stdout tail length = limits.out_limit
cheaprl/environments/sandbox.py       | 12 +++++++-----  SandboxLimits.out_limit (default 8000, unchanged behaviour);
                                                         run_many accepts (files, argv[, stdin])
```

- Both changes are additive, and the defaults keep the previous behaviour.
- The stdin channel lets the hidden verifier reach the checking sandbox without ever touching its filesystem. The agent's sandbox never contains the verifier.
- The fast test suite passes 84/84 after these changes.
- **No unsuccessful mechanism was added to the runtime.** Dynamic sampling was already an opt-in `TrainConfig` flag (default off) and stays opt-in, now with a documented negative CPU result.
- All Phase 6 experiment code lives in `scripts/phase6/`, outside the runtime package, and historical experiments are preserved there.

## Remaining limitations (ranked)

1. **F1 semantic correctness.** The 0.5B model writes plausible but wrong content: 31–36 of the remaining failures.
2. **Git state reasoning (F6).** 0/10 blind git tasks for every model.
3. **Structural generalisation.** Blind gains are near transfer of trained idioms. D, E and the L3 workflow templates stay at 0.
4. **RL after SFT narrows behaviour and can destroy transfer.** This was not fixed in Round 2.
5. **Single seed throughout.** All effects are preliminary.
6. **Untested and blocked.**
   - UNTESTED: Track B (multi-turn, error recovery, F7) and simulation assistance.
   - BLOCKED: DeepSeek comparison.
