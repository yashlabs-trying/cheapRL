# Ablation study (spec §22)

**Design.** All conditions share one seed (0). Each condition differs from its comparison partner in exactly one factor.

**Outcomes measured on:**
- dev, used for selection;
- blind, evaluated once after freezing.

**Every finding is single-seed and preliminary.** No condition was repeated with more seeds. The CPU budget went to the required controls instead; see "Not done".

## Conditions and outcomes

| | Condition | Differs from | by | Dev pass@1 (30) | **Blind pass@1 (60)** |
|---|---|---|---|---|---|
| A | Base | — | — | 2 | 2 |
| B | V1: GRPO from base, 55 steps | A | GRPO | 2 | 2 |
| H | V1-continued: B + 25 steps | B | +25 GRPO steps (more compute) | 2 | 2 |
| D | SFT-only | A | verified SFT | 2 | **17** |
| C | **V2**: D + dynamic GRPO, 25 steps | D | GRPO with dynamic sampling | 2 | 10 |
| F | V2-ordinary: D + GRPO, 25 steps | C | no dynamic sampling | 3 | 11 |
| E | TRL matched (3 steps, same 12 tasks) | B's first 3 steps | framework (TRL GRPOTrainer vs cheapRL) | — | — (no model was frozen) |
| G | DeepSeek | — | — | BLOCKED | BLOCKED |

## What each comparison isolates (blind, paired; details in STATISTICAL_ANALYSIS.md)

| Comparison | Factor | Δ blind | Wins/losses | Exact McNemar p | Reading |
|---|---|---|---|---|---|
| D vs A | supervised warm start | **+0.250** | 15 / 0 | 6.1e-5 | **Large, robust effect.** It holds under the template-cluster bootstrap [+0.05, +0.48]. |
| B vs A | Round 1 GRPO | 0.000 | 0 / 0 | 1.0 | no effect |
| H vs B | +25 GRPO steps | 0.000 | 0 / 0 | 1.0 | more RL compute alone did nothing |
| C vs D | GRPO after SFT | **−0.117** | 0 / 7 | 0.016 | **harmful**: C10_rename_column 5/5 lost, F9 2 lost |
| F vs D | ordinary GRPO after SFT | −0.100 | 0 / 6 | 0.031 | harmful; same mechanism |
| C vs F | dynamic vs ordinary sampling | −0.017 | 0 / 1 | 1.0 | no measurable difference in outcome |
| C vs A | full Round 2 system | +0.133 | 8 / 0 | 0.0078 | positive, **entirely because of SFT** (C < D) |

**Attribution.**
- Every blind improvement over base comes from **supervised fine-tuning on verified train references**.
- The RL stage after SFT removed 7 of SFT's 15 wins. The RL stage from base added nothing.
- **No blind improvement in this study can be credited to reinforcement learning.**

## Dynamic vs ordinary sampling (F): the costs

| Accounting | V2 (dynamic) | V2-ordinary | Ratio dyn/ord |
|---|---|---|---|
| GRPO steps | 25 | 25 | 1.00 |
| Optimizer updates | 24 | 22 | 1.09 |
| Useful (mixed) groups | 62 | 41 | 1.51 |
| Generated tokens | 70,517 | 32,437 | 2.17 |
| GRPO wall time | 2.56 h | 0.99 h | 2.59 |
| Useful groups / hour | 24.2 | 41.6 | 0.58 |
| Useful groups / 10k tokens | 8.8 | 12.6 | 0.70 |
| Dev / blind pass@1 | 2 / 10 | 3 / 11 | — |

- Dynamic sampling increases useful groups **per step** (+51%). By every compute-normalised measure it is less efficient: 2.6× the wall time for 1.5× the useful groups.
- It also gave no better model.
- **Cause.** On CPU, generation is 76–95% of the step, and the redraws (mean 2.88 rollout rounds per step) are paid in full.
- **The spec warned about exactly this.** DAPO's GPU-scale gain did not transfer to this setting.

## Equal-budget comparison of the main conditions

| Model (from base) | Optimizer updates | Generated tokens | Useful groups | Wall time | Blind |
|---|---|---|---|---|---|
| V1 | 11 | 141,556 | 13 | 4.19 h | 2 |
| V1-continued | 15 | 209,575 | 17 | 5.78 h | 2 |
| SFT-only | 150 SFT steps | 0 (teacher-forced on 300 demos × 2 epochs) | n/a | **1.68 h** | **17** |
| V2 | 150 SFT + 24 GRPO | 70,517 | 62 | 4.24 h | 10 |
| V2-ordinary | 150 SFT + 22 GRPO | 32,437 | 41 | 2.67 h | 11 |

- **Equal wall time:** V1 (4.19 h) and V2 (4.24 h) used the same budget. V2 won 8 tasks and lost 0 against V1. But SFT-only, with **40% of that budget**, beat both.
- **Equal GRPO steps:** V2 vs V1-continued (25 steps each) shows the SFT-started run doing far better: 62 vs 4 useful groups, blind 10 vs 2. Again, that difference is SFT's.
- The conclusion holds under every accounting: wall time, GRPO steps, useful groups and tokens.
- Optimizer updates are not comparable across SFT and GRPO, because one SFT step and one GRPO step have different costs and different signal, so we draw no conclusion from that column alone.

## TRL matched subset (E)

Both runs use:
- the same model, revision, fp32 CPU and 4 threads;
- LoRA r8/α16 on q/k/v/o;
- lr 2e-5 constant, β = 0, token-level ("dapo") loss, group-scaled advantages;
- 4 prompts × G4, max 320 tokens, T 1.0;
- the same 12 train tasks in the same order and the same sandbox reward.

| Steps 1–3 | cheapRL (V1 run) | TRL GRPOTrainer 1.21.0.dev0 |
|---|---|---|
| Wall time | **784 s** (261 s/step) | 3,683 s (1,228 s/step) |
| Generation | 755 s for 8,160 tokens = **10.8 tok/s** | 1,567 s for about 8,034 tokens = 5.1 tok/s |
| Reward / verification | 29 s | 30 s |
| Loss + backward | ≈ 0 s (no useful group, so no backward) | 664 s (TRL runs the loss even when all advantages are 0) |
| Successes / useful groups | 0/48 / 0 | 2/48 / 2 (steps 1 and 2; std 0 at step 3) |

**Reading.**
- On the same work, cheapRL's rollout engine generated about 2.1× faster.
- cheapRL also skips the backward pass for zero-advantage groups, while TRL spent 664 s on loss computation over three steps.
- Over these 3 steps, the per-step cost ratio is about 4.7×.
- The two frameworks sampled different completions: TRL happened to draw 2 successes, cheapRL 0. So the *learning* comparison over 3 steps is not informative; this compares **compute only**.
- One difference remains: TRL uses Bessel-corrected std, and that only affects steps with useful groups.

## Not done (with reason)

| Item | Status | Reason |
|---|---|---|
| Extra seeds for the most promising condition (SFT-only) | **UNTESTED** | Each SFT run costs 1.7 h, and blind evaluation is one-shot by protocol. The SFT result is single-seed and preliminary. |
| Optional simulation-assisted conditions | **UNTESTED** | Not attempted |
| Track B multi-turn | **UNTESTED** | Not attempted |
| DeepSeek | **BLOCKED** | No authorized endpoint |
