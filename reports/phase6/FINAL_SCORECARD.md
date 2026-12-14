# Final competitive scorecard (spec §30)

**What every number here is.**
- **Measured on the final blind benchmark:** 60 tasks, 12 unseen templates, sha256 `1a6fc26e…`, evaluated once after freezing.
- Greedy decoding unless stated. Same frozen harness, Track A one-shot.
- Diag and dev numbers are **not** mixed in.
- Single seed per training condition.

**Models.**

| Model | Adapter |
|---|---|
| Base | Qwen2.5-Coder-0.5B-Instruct @ `ea3f2471cf1b1f0db85067f1ef93848e38e88c25` |
| V1 | `results/phase6/train/v1/adapter_step055.pt` |
| V2 | `results/phase6/train/v2/adapter_step025.pt` |
| SFT-only (control) | `results/phase6/train/sft/adapter_final.pt` |

## Required format

| Metric | Base Qwen | Qwen V1 | Qwen V2 | DeepSeek |
|---|---|---|---|---|
| Python engineering (A, /10) | 2 | 2 | 4 | BLOCKED |
| Git engineering (B, /10) | 0 | 0 | 0 | BLOCKED |
| SQL engineering (C, /10) | 0 | 0 | 5 | BLOCKED |
| Filesystem/configuration (D, /10) | 0 | 0 | 0 | BLOCKED |
| Dependency repair (E, /10) | 0 | 0 | 0 | BLOCKED |
| Multi-step workflows (F, /10) | 0 | 0 | 1 | BLOCKED |
| Overall verified success (/60) | 2 (3.3%) | 2 (3.3%) | 10 (16.7%) | BLOCKED |
| Advanced task success (L3, /30) | 0 | 0 | 0 | BLOCKED |
| Pass@1 (greedy) | 0.033 | 0.033 | 0.167 | BLOCKED |
| Pass@4 (T = 1.0, unbiased, n = 4) | 0.033 | UNTESTED (not sampled) | **0.300** | BLOCKED |
| Recovery success | UNTESTED (Track A is one-shot; Track B not run) | UNTESTED | UNTESTED | BLOCKED |
| Invalid tool calls (no executable action) | 1.7% | 1.7% | 0.0% | BLOCKED |
| Tokens per success | 6,502 | 7,434 | 467 | BLOCKED |
| Time per success (wall, local CPU) | 868 s | 953 s | 94 s | BLOCKED |
| Native operations per success | 2.0 | 2.0 | 1.6 | BLOCKED |
| Local peak RAM (eval process) | 2,829 MB | 2,825 MB | 3,060 MB | n/a (remote) |
| API cost | $0 (local) | $0 (local) | $0 (local) | BLOCKED |

**Local runs are not free.** The CPU time per success was:
- base: 2,616 s;
- V1: 2,753 s;
- V2: 223 s.

## Controls (same benchmark, same protocol)

| Metric | SFT-only | V2-ordinary | V1-continued |
|---|---|---|---|
| A / B / C / D / E / F (/10 each) | 4 / 0 / **10** / 0 / 0 / 3 | 4 / 0 / 5 / 0 / 0 / 2 | 2 / 0 / 0 / 0 / 0 / 0 |
| Overall (/60) | **17 (28.3%)** | 11 (18.3%) | 2 (3.3%) |
| L3 (/30) | **5** | 0 | 0 |
| Pass@4 | 0.233 | UNTESTED | UNTESTED |
| Invalid tool calls | 0.0% | 0.0% | 3.3% |
| Tokens per success | 249 | 413 | 6,974 |
| Time per success | 43 s | 73 s | 814 s |
| Native operations per success | 1.59 | 1.73 | 2.0 |
| Peak RAM | 2,829 MB | 2,982 MB | 2,840 MB |

## How to read this

0. **Pass@4 vs base:** V2 0.300 (16 wins, 0 losses), SFT 0.233 (12 wins, 0 losses). Both survive Holm correction. V2 and SFT do not differ significantly at pass@4 (p = 0.29). Base's pass@4 equals its greedy result (same 2 tasks).
1. **The best measured system is the SFT-only control, not V2.** V2 is reported as the pre-registered Round 2 model. It was **not** swapped for the better control after blind results were seen.
2. **V2 vs base:** +8 tasks, 0 losses, exact McNemar p = 0.0078. This does not survive Holm correction over 15 comparisons (0.070), and the template-cluster interval is [0.00, +0.32]. The whole gain comes from the SFT stage.
3. **Against the spec's success targets:**
   - **Minimum viable learning.** Met by SFT-only: a statistically supported improvement (Holm-adjusted p 9.2e-4, template interval excludes 0) with no losses on easier tasks. Generalisation to unseen *templates* is verified; to unseen *structures* it is limited (near transfer). **Not met by V1.** For V2 it is marginal (not significant after correction).
   - **Strong specialisation** (+15–20 points, several categories, fewer invalid calls):
     - SFT-only: +25.0 points across 3 categories (A, C, F), invalid calls 1.7% → 0%. Error recovery: UNTESTED.
     - V2: +13.3 points, below the target.
   - **Frontier challenge / exceptional result:** **BLOCKED.** There is no DeepSeek measurement, so nothing is claimed in either direction.
