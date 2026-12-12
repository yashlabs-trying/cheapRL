# Final repair verdict

**Scope:**
- Branch `repair/learning-and-runtime`, worktree `cheapRL-repair`, based on 90fd51a.
- The frozen reference checkout is untouched. Nothing was pushed.
- All evidence is CPU-only (i5-1155G7, Windows). No GPU claims are made.

| # | problem | verdict | one-line evidence |
|---|---|---|---|
| 1 | RL failure (10/30 → 4/30, A×30 → D×30) | **CONDITIONALLY FIXED** | Root cause fixed and tested; no collapse in 5 corrected runs. Learning not demonstrated at local budget. |
| 2 | KV memory not shared after the first token | **FIXED** | Segmented persistent KV stores the prefix once: 70–96% less physical KV, greedy-identical in 36/36 configs. |
| 3 | Dense O(T²) shared-prefix training attention | **CONDITIONALLY FIXED** | Exact mask-free tree path, auto-selected above a 256 MB mask; dense stays faster on CPU at practical sizes. |
| 4 | Unprofitable cache on cheap tasks (0.91–0.95×) | **FIXED** | Engine defects removed: 2.64× overall, cheap third 2.37×, 98/100 wins, 100/100 correct, 0 invalid reuse. |
| 5 | Ineffective prefix-affinity scheduler | **REMOVED** | Neutral in simulation and worse than simple grouping on the real model; deleted (−160 lines). |

## Problem 1: details

### Root cause (RL_FAILURE_ROOT_CAUSE.md, RL_MATHEMATICAL_AUDIT.md)
- **Update size:** lr 1e-3 Adam takes a ±lr step on every coordinate regardless of signal strength. Only 1 of 8 groups was informative, and the update pushed a global letter prior. KL to base was 1.43.
- **Metric:** a label metric with a silent "A" fallback inflated scores.

### Repairs
- **Optimizer settings:** lr 1e-4.
- **Advantages:** std-scaled group advantages; zero-variance groups are dropped.
- **Log-probs:** temperature-consistent behavior logprobs; EOS is kept.
- **Metric:** verified-execution success.
- **Caching:** policy-versioned KV.
- **Multiple-choice tasks:** option rotation in training and position-invariant scoring in evaluation.
- **Correctness proof:** gradient equivalence across the independent, dense and tree paths, < 1e-11 in fp64 and about 3e-5 on the real model.

### Why only conditionally fixed
- Five runs under the corrected protocol (GRPO ×2 seeds, SFT, RFT, dynamic sampling) all stay within −2..+5 of the frozen model's 8/64. None is significant; the best is p=0.06.
- **Even SFT on oracle demonstrations does not learn.** The limit is the 12-step budget and model capacity on this CPU, not the objective.
- A longer run (100+ steps, 3 seeds) is needed to show positive learning. That exceeds this milestone's local budget.

### Second trap, found and closed
- Unrotated multiple-choice evaluation produced false "significant" gains (p≈0.007), which were letter-prior shifts.
- This is now prevented by construction and covered by a regression test.

## Restrictions that apply to "FIXED" items

- **Persistent KV:**
  - Branches decode in lockstep; there is a single shared level.
  - Decode speed is 0.65–1.65× vs HF batched; it is faster only with 16 or more branches.
- **Cache:** the gains are on Windows, where process start is about 0.5–1.1 s. They were measured at `repaired=True`. The frozen path remains only as a baseline.

## Not done or blocked

- **BLOCKED:** FlexAttention and compiled kernels (no compiler), and all GPU behavior.
- **DEFERRED:**
  - Shaped-reward run.
  - LR sweep under the corrected protocol.
  - Policy-entropy logging.
  - Chunked log-prob computation, to fix the crash at 2,048 scored positions.
  - Batching evaluation across rotations.
- **Incidents during the work:**
  - The local model cache was deleted by an external process mid-milestone. With the user's approval, the same pinned revision was re-downloaded.
  - Two training runs were lost to session restarts and rerun.

## Bottom line

- **Fixed:** the runtime problems. KV sharing and cache profitability are fixed, and the scheduler is gone.
- **Conditionally fixed:**
  - Training attention: the T² mask is now optional.
  - RL: it is now correct and stable, but whether it improves an agent is unproven at the local budget. The reports say so rather than claim learning.

Test results are in `results/repair/pytest_final.txt`.
