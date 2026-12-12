# Tree Attention Complexity (Problem 3)

## Definitions
N branches, shared prefix P, suffix S (uniform), T = P + N·S packed tokens.

```
A_independent = N (P+S)(P+S+1)/2                    causal pairs, N separate sequences
A_tree        = P(P+1)/2 + N (P·S + S(S+1)/2)       logical tree: prefix once, no sibling pairs
A_dense       = T^2  evaluated (dense (T,T) additive mask; SDPA math kernel cannot skip masked pairs)
mask bytes    = 4 T^2 (fp32), plus the T^2 probability tensor per head per layer kept for backward
```

## Analytic table (`tree_attention.attention_pairs`, full matrix in `results/repair/tree_attention_analytic.json`)

| N | P | S | indep. tokens | packed tokens | indep. pairs | tree pairs | dense pairs | dense mask | tree/indep | dense/indep |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 64 | 16 | 640 | 192 | 2.59e4 | 1.14e4 | 3.69e4 | 0.1 MB | 0.44 | 1.42 |
| 8 | 256 | 16 | 2176 | 384 | 2.97e5 | 6.68e4 | 1.47e5 | 0.6 MB | 0.22 | 0.50 |
| 8 | 1024 | 16 | 8320 | 1152 | 4.33e6 | 6.57e5 | 1.33e6 | 5.1 MB | 0.15 | 0.31 |
| 16 | 1024 | 16 | 16640 | 1280 | 8.66e6 | 7.89e5 | 1.64e6 | 6.2 MB | 0.09 | 0.19 |
| 32 | 256 | 16 | 8704 | 768 | 1.19e6 | 1.68e5 | 5.90e5 | 2.2 MB | 0.14 | 0.50 |
| 32 | 1024 | 64 | 34816 | 3072 | 1.90e7 | 2.69e6 | 9.44e6 | 36 MB | 0.14 | 0.50 |
| 32 | 2048 | 256 | 73728 | 10240 | 8.50e7 | 1.99e7 | 1.05e8 | 400 MB | 0.23 | **1.23** |
| 8 | 2048 | 256 | 18432 | 4096 | 2.12e7 | 6.56e6 | 1.68e7 | 64 MB | 0.31 | 0.79 |
| 2 | 64 | 256 | 640 | 576 | 1.03e5 | 1.01e5 | 3.32e5 | 1.3 MB | 0.98 | **3.23** |

Observations:
* The dense packed path evaluates **more** attention pairs than independent training whenever suffixes dominate (low sharing: N=2, S≫P), and also at large N·S (sibling pairs grow as N²S²). The logical tree is never worse than independent.
* **Token count, not attention, dominates CPU cost at feasible sizes.** For Qwen2.5-0.5B the non-attention work is ≈0.7 GFLOP per token forward, while one attention pair costs ≈ 24 layers × 2 × 2 × 896 ≈ 86 KFLOP. Attention therefore equals the linear-layer cost only at about 8,300 pairs per token. Dense packing evaluates T pairs per query token, so its quadratic waste matters only when T ≳ several thousand tokens. At the sizes we can train locally (T ≤ 1,300), packed tokens, not pairs, determine runtime. This is why packing's measured benefit tracks the token reduction.
* Memory, not FLOPs, is the first dense-path failure locally. The SDPA math path keeps `H × T²` probabilities per layer for backward: 14 × T² × 4 B × 24 layers ≈ 1.3 GB at T=2048 and 34 GB at T=10,240. The segmented path keeps `H × (P² + N·S·P + N·S²)`.

## Candidates

| Candidate | Status | Notes |
|---|---|---|
| A. Adaptive dense packing | **retained** | Dense path within a mask/probability memory budget, otherwise segmented. Independent batching when there is no sharing (`P` small vs `S`). |
| B. Block-sparse (FlexAttention BlockMask) | **BLOCKED locally** | Requires `torch.compile`/inductor kernels. No C++ compiler on this Windows host (and no CUDA), and eager FlexAttention materializes the full score matrix. The GPU experiment is specified in `TREE_ATTENTION_RESULTS.md`. |
| C. Differentiable segmented attention | **implemented** (`cheaprl/training/tree_attention.py`, about 110 lines) | Prefix causal attention computed once. All N·S branch queries attend to prefix keys in one GEMM, plus per-branch causal blocks, merged by exact LSE. Autograd flows through the shared prefix keys and values (sum over branches). |
