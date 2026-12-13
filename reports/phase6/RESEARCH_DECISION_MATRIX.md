# Research decision matrix (spec §20–21)

## Failure classes ranked by measured frequency

Sources: the base and V1 failure audits, the learning-signal run, and the V1 training logs.

| Rank | Class | Evidence | Impact |
|---|---|---|---|
| 1 | **F2 Sparse reward** | base train p = 0.025 (3/120). V1: 13/220 useful groups. 44/55 steps had no gradient. | Blocks RL completely: V1 used 4.2 h for 11 updates, and 17/30 dev greedy outputs were byte-identical to base. |
| 2 | **F9 Repetition / overlong** | 25/54 base diagnostic failures (46%). Truncation rate 41.7% on diag. | Most samples never become an action. They also cost the full 320–384 tokens, which is the most expensive way to fail. |
| 3 | **F5 Environment comprehension** | 13/54 diag (24%), 10/28 dev (36%). SQL typed into bash, the absent `sqlite3` CLI, wrong module paths. | Whole categories score zero (C, E, F on dev). |
| 4 | **F1 Wrong solution** | 12/54 diag, 9/28 V1 dev. Edit is plausible, verifier rejects it. | This is real capability. Least treatable at 0.5B. |
| 5 | **F4 Action format** | 2/54 diag, 5/28 dev. No parsable action, or a `path/to/file` placeholder. | Small. |
| 6 | **F13 Runtime** | V1 stopped at step 55 at the RAM floor. Step time is 95% generation. | Caps every training budget on this host. |
| — | F3, F6, F7, F8, F10, F11, F12, F14 | See FIRST_FAILURE_AUDIT.md. Each is rare, or not testable in Track A. | — |

## Candidates

| Candidate | Failure addressed | Supporting research | Expected mechanism | CPU cost | Memory | Extra rollouts | Correctness risk | Smallest implementation | Required ablation | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| **C: Verified supervised warm start** | F2, F9, F5, F4, F8 | R1 cold start; SWE-smith filtered trajectories; Yue et al. (RL cannot exceed base coverage); Cai et al. (guidance before RL) | Imitating 300 verified one-action replies teaches the action format, the tools that exist (python3 + sqlite3 module, not the CLI), and stopping (`<|im_end|>` straight after the action). This should raise train p into the range where GRPO groups are mixed. | ≈ 600 forward/backward passes of ~700 tokens (est. < 1 h) | Same as RL (response-only logits) | 0 (references already exist and are verified) | Low. Demonstrations come from **train only** and each passed the real verifier. Risk: imitation of template-specific scripts may not transfer to unseen templates (F12), which is exactly what diag and blind measure. | `scripts/phase6/sft.py` (exists) | **SFT-only** vs base; SFT+RL vs SFT-only | **ADOPT** |
| **B: Dynamic sampling** | F2, F3 | DAPO; DeepCoder offline filtering | Redraw zero-variance groups (≤ 2 redraws) so more steps carry a gradient | 0 code (cheapRL has it) | 0 | Up to 2× per step, counted | Low. Redraw cost is counted in `draws` and `generated_tokens`. | `train.py --dynamic` | **Dynamic vs ordinary** at an equal number of steps, compared on useful groups per second and per generated token | **ADOPT** (after C; worthless while p ≈ 0.02) |
| A: Difficulty curriculum | F2 | Cai et al.; DeepCoder | Train first on tasks with 0 < p < 1 | Needs p per task: 300 tasks × k samples ≈ 2 h+ | 0 | Large | Low | id-file pool (`--pool`) | curriculum vs uniform | **DEFER**. Its measurement cost exceeds a GRPO run. Dynamic sampling gives a cheap online form of it. |
| D: Intermediate reward shaping | F2 | — | Partial credit for e.g. a valid action | Low | 0 | 0 | **High.** Rewarding "valid action" teaches format but not correctness, and it is an obvious F10 exploitation route. | — | — | **REJECT** |
| E: Context/action simplification | F4, F5 | mini-swe-agent | Smaller prompt, simpler schema | Low | 0 | 0 | Confounds the comparison with V1 and DeepSeek. The harness must stay identical. | — | — | **REJECT for Round 2.** The harness stays frozen; the system prompt already states that there is no sqlite3 CLI. |
| F: Objective changes (clip-higher, Dr. GRPO no-std / no-length-norm, overlong filter) | F9, F11 | DAPO; Dr. GRPO | — | 0 | 0 | 0 | — | — | — | **REJECT.** Clip never activates: we are strictly on-policy, and clip_frac was 0 at all 55 steps. At G = 4 no-std is only a rescaling (×≤ 2.3). The overlong filter would remove the negative signal on looping samples. |
| G: Rejection fine-tuning on own successes | F2 | STaR; R1 rejection-SFT | SFT on verified self-generated successes | Low | 0 | 0 | Low | `sft.py` with a demos file | — | **DEFER.** V1 has only 11 distinct successful tasks. |

## Round 2 plan: two changes, each with its own ablation

1. **C, verified SFT warm start** from the **original frozen base** (not from V1, for a clean comparison).
   - Data: 300 train demonstrations, 2 epochs, lr 1e-4, batch 4, cosine schedule, LoRA r8 on q/k/v/o, the same adapter shape as V1.
   - The adapter is frozen as **SFT-only**.
2. **B, GRPO with dynamic sampling** starting from the SFT adapter.
   - Everything else is identical to V1: lr 2e-5, 4 × G4, T 1.0, max_new 320, β 0, seed 0.
   - The result is **V2**.

**Controls**, set before any training, as far as the CPU budget allows:

| Condition | Definition | Isolates |
|---|---|---|
| A. Base | untrained | — |
| B. V1 | GRPO from base, 55 steps | Round 1 |
| D. SFT-only | change C alone | contribution of SFT |
| C. V2 | SFT + dynamic GRPO, N steps | Round 2 system |
| F. V2-ordinary | SFT + GRPO **without** dynamic sampling, the same N steps | contribution of dynamic sampling |
| H. V1-continued | V1 + N further GRPO steps, the same N steps | "more RL compute" (equal rollout batches) |
| E. TRL matched | `trl_matched.py`, 3 steps on the same tasks, model, LoRA and reward | per-step cost of cheapRL vs TRL |
| G. DeepSeek | **BLOCKED** (no authorized key) | — |

**Budgets and selection, fixed in advance.**
- N is fixed at 25 GRPO steps or 2.5 h, whichever comes first.
- Snapshots are taken at steps 10 and 20, plus the final step.
- The V2 checkpoint is chosen **on dev only**, with ties going to the later step.
- V2-ordinary and V1-continued use their final step.
- Every condition is a single seed, so every finding from it is **preliminary**.

**Equal-budget accounting.**
- All conditions report optimizer updates, generated tokens, useful groups, CPU time and wall time.
- No claim of better learning efficiency will rest on a single accounting method.
