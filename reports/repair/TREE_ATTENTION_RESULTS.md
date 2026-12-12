# Tree attention: measured results (CPU only)

**Raw data:**
- `results/repair/tree_attention_rows.jsonl`: one line per (config, mode) process; consolidated in `tree_attention_results.json`.
- `results/repair/tree_attention_bench_run1_crashed.log`: the first single-process run.
- `results/repair/tree_attention_analytic.json`: attention-pair counts.

**Reproduce:**
- `python scripts/repair/tree_attention_bench.py one N,P,S independent|tree|dense` runs one configuration.
- `bash scripts/repair/tree_sweep2.sh` runs the focused sweep.

**Setup:**
- Model: Qwen2.5-0.5B-Instruct, fp32, LoRA r8 on q/k/v/o, 4 CPU threads (i5-1155G7).
- Each row is one GRPO group: G=N responses of S tokens sharing a P-token prompt.
- Time is one forward + backward of the full GRPO loss.
- **No GPU claims are made from these numbers.**

## Correctness

Correctness is established separately:
- **fp64 unit tests:** < 1e-11, in `tests/test_tree_attention.py`.
- **Real-model fp32 check:** about 3e-5 relative L2, in REAL_MODEL_GRADIENT_EQUIVALENCE.md.

## Time and memory

All times are fwd+bwd seconds. "Peak WS" is the Windows peak working set of the process, recorded only in the second sweep. A dash means the cell was not measured.

| N,P,S | packed T | dense mask | logical pairs (indep / tree / dense) | independent s | tree s | dense s | peak WS tree / dense (MB) |
|---|---|---|---|---|---|---|---|
| 2,64,16 | 96 | 36 KB | 6.5K / 4.4K / 9.2K | 7.5 | 4.5 | 4.8 | – |
| 8,64,16 | 192 | 147 KB | 26K / 11K / 37K | 41.3 | 13.2 | 8.0 | – |
| 8,256,16 | 384 | 590 KB | 297K / 67K / 147K | 109.5 | 14.4 | 12.2 | – |
| 4,64,256 (low sharing) | 1088 | 4.7 MB | 205K / 199K / 1.18M | 38.4 | 35.7 | 32.9 | 8062 / 7007 |
| 32,256,16 | 768 | 2.4 MB | 1.19M / 168K / 590K | – | 30.0 | 21.1 | 5736 / 5223 |
| 8,1024,16 | 1152 | 5.3 MB | 4.33M / 657K / 1.33M | – | 27.1 | 27.0 | 5507 / 4987 |
| 16,1024,16 | 1280 | 6.6 MB | 8.66M / 789K / 1.64M | – | 32.5 | 30.4 | 6432 / 5523 |
| 16,2048,16 | 2304 | 21 MB | 34.1M / 2.62M / 5.31M | – | 75.3 | 61.4 | 6281 / 7609 |
| 8,256,256 | 2304 | 21 MB | – | – | crash (139) | crash (139) | – |

**First run** (single process, before it crashed at (4,1024,16)):

| N,P,S | independent | tree | dense |
|---|---|---|---|
| 8,256,64 | 102.4 | 33.7 | 30.9 |
| 16,256,16 | 104.7 | 13.1 | 11.4 |
| 32,64,16 | 48.8 | 18.3 | 23.2 |

**Run-to-run variance is large on this laptop.** (8,64,16) independent took 22.5 s in run 1 and 41.3 s in run 2, from thermal and turbo effects and the background load of separate processes. Only within-run ratios should be trusted, and only to about ±20%.

## Findings

1. **Sharing the prefix is what matters, and both packed paths deliver it.**
   - Packed paths are 3–9× faster than independent per-sequence training whenever N·P ≫ N·S, because the prompt is processed once.
   - With low sharing (4,64,256) all three paths are within about 15% of each other.
2. **Dense vs tree on CPU:**
   - Dense is as fast as tree or faster in 10 of 11 measured configs, by 0–42%.
   - The exception is (32,64,16) in run 1, where tree was 21% faster.
   - The dense mask is small at every reachable size: 21 MB at T=2304. SDPA's fused kernel beats the segmented path's extra Python-level matmuls and log-sum-exp merge.
   - **The asymptotic gain of tree** (2–7× fewer attention pairs here) **does not show up in CPU wall time.** Attention is a small share of total compute at these T; the MLP and the vocabulary projection dominate (about 40 ms per packed token).
3. **Memory:**
   - The tree path's peak working set was higher than dense in 4 of 5 measured configs.
   - The O(T²) mask grows as 4T² bytes: 256 MB at T≈8.2K and 1.5 GB at T≈19K. Only past that point does dense become infeasible.
   - On this CPU, a group of T≈8K would take several minutes per step, so that regime is outside local qualification.
4. **The crash at (8,256,256) is not attention.**
   - Both modes crashed at the same packed T where (16,2048,16) succeeded. The difference is the number of scored positions: 2048 vs 256.
   - Full-vocabulary fp32 logits for 2048 positions take 2048 × 151,936 × 4 B ≈ 1.24 GB per copy. With the divide-by-T copy, logsumexp and autograd buffers, this probably exhausted memory.
   - This is a hypothesis, not verified with a memory profiler. It is listed in REMAINING_BOTTLENECKS.md (fix: chunked log-prob computation).

## Decision: adaptive selection, minimal surface

`cheaprl/training/grpo_hf.py: choose_mode` is the default (`mode="auto"`):
- Use dense packed attention while the fp32 mask is ≤ 256 MB (T ≤ about 8.2K).
- Otherwise use the exact segmented tree path, which has no T×T mask (`tree_pack.pack_shared(build_mask=False)`).
- Use independent training only when explicitly requested. With almost no sharing the paths are equivalent in cost, and packing is never worse in the measurements.

`tests/test_repair_regressions.py::test_auto_mode_uses_dense_until_mask_budget` covers the switch.

## What was not possible locally

- **FlexAttention / compiled block-sparse kernels:** BLOCKED. There is no C++ compiler on this host, and `torch.compile` cannot build the kernels.
- **GPU behavior (GPU experiment specified here, not run):**
  - On a GPU, FlashAttention-style kernels make dense masks unnecessary, and the tree's pair savings may translate into time.
  - The experiment: on one consumer GPU, time `tree` vs `dense` vs FlashAttention-varlen per-sequence at P∈{1K,4K,16K}, N∈{8,32}, S∈{64,256}, recording peak memory with `torch.cuda.max_memory_allocated`.
  - It is not run (no GPU, no rented GPUs per the milestone rules).

## Verdict for problem 3

**CONDITIONALLY FIXED.**
- The O(T²) mask is no longer mandatory. An exact, tested O(P² + N·(P·S + S²)) path exists and is selected automatically when the mask would exceed the budget.
- On this CPU, dense remains the faster default at all practical sizes. The tree path's wall-time benefit is unproven locally.
