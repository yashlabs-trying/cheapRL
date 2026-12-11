# Performance Ceiling

## 1. Cost model

For a group of `N` rollouts sharing a prefix of `P` tokens with unique per-branch work `U`:

```
C_baseline  = N * (C_prefill(P) + C_unique(U))
C_optimized = C_prefill(P) + N * C_unique(U) + C_reuse_overhead
```

Token-level ceiling (assuming perfect reuse, no overhead):

```
token_speedup_max = N * (P + U) / (P + N*U)
```

For a multi-level tree, replace `P` with the sum of shared ancestors on each path and apply the same argument at every branch point.

## 2. What was measured vs the ceiling

### 2.1 Model prefill — a 14-turn chain

* Baseline (sliding window, window 4): 2382 computed prefill tokens, 32.1 s.
* Append-only with exact KV reuse: 567 computed tokens, 10.9 s.
* Ratio: **4.20× fewer tokens**, 2.95× less prefill wall time.

The token ratio is close to the achievable ceiling for this dialogue: the remaining 567 tokens are the initial prefill plus genuinely new action/observation tokens. The gap between 4.20× tokens and 2.95× time is fixed per-call overhead (Python, attention setup, tokenization, cache construction). That overhead is the reason token savings do not translate one-for-one.

For a one-shot branch group with `P=100`, `U=50`, `N=8`: ceiling `8*150/(100+400) = 2.4×`. Our 8-branch batched decode measured **3.63× wall** (1.64 s → 0.45 s), above the token ceiling because batching also amortizes kernel/launch overhead. This will differ on a GPU.

Append-only has a cost: total context 4478 vs 2382, retained KV 13.9 MB, and higher decode attention. It is not free.

### 2.2 Training — packed tree

With `P=16`, branch suffixes of 5–8 tokens, masked observations:

| N | token reduction | gradient error (fp64) |
|---:|---:|---:|
| 2 | 37.2% | 8.9e-16 |
| 4 | 53.3% | 1.3e-15 |
| 8 | 62.2% | 2.4e-15 |
| 16 | 66.7% | 8.0e-15 |
| 32 | 68.9% | 2.1e-14 |

Ceiling for `P=16`, `U=6.5`, `N=32`: `1 − (16+32*6.5)/(32*(16+6.5)) = 68.8%`. Measured 68.9%. The packed implementation is at the token ceiling for this shape.

Backward time at 8 branches: 5.03×. That is *better* than the 62.2% token reduction would suggest (2.6×), because the shared prefix’s attention/MLP is executed once instead of 8 times; the remaining work is dominated by unique suffix passes and the `O(T²)` mask.

**Ceiling limitation:** the mask is quadratic in total packed length. At 32 branches × 8 tokens + 16 prefix, the mask is 272×272 per layer; it is compute-cheap but memory-heavy. Packing stops helping when suffixes are long and the shared prefix is short.

### 2.3 Engine — 40-task interleaved suite

* Independent: 7.081 s/task.
* Full: 5.772 s/task.
* Achieved: 1.145× mean, 1.461× on the expensive third.

What prevents a larger speedup:

1. **Unique work is irreducible.** Every branch must verify its own candidate; the broken and cosmetic branches are unique. That is roughly 4 of 8 verifications.
2. **Process startup.** Each verification is a Python subprocess (~100–200 ms on Windows). Reuse removes duplicate startups, not unique ones.
3. **Hashing/bookkeeping.** 7–11 ms per branch for tree walks, keys, SQLite, snapshot bookkeeping.
4. **Snapshot/clone.** 143 ms per 40-file workspace; on cheap tasks this exceeds the saved verification.
5. **Amdahl.** If 60% of work is unique, even eliminating all shared work yields at most 2.5×.

The measured warm-cache run (86.2 s vs 734.8 s independent, 8.5×) is an upper bound for *re-evaluating the same tasks*, not for exploration.

### 2.4 Pipeline

Real 3-stage workload: 5.36 s → 3.20 s (1.67×). The ceiling is `max(stage_total)` rather than `sum(stage_total)`: with stage totals ~2.2 s, ~1.1 s, ~2.2 s plus startup, 1.67× is close to the practical bound. More workers do not help a serial bottleneck (the training stage had one worker).

## 3. Where the remaining time goes

| Layer | Dominant cost | Bound by |
|---|---|---|
| Model prefill (CPU) | 0.5B fp32 matmuls | compute + memory bandwidth |
| Model decode | KV reads | memory bandwidth (copy-on-append amplifies) |
| Training (CPU) | 24-layer backward | compute; LoRA still backprops through the base |
| Engine | subprocess startup + FS clone | OS process/file cache |
| Cache | tree hashing + SQLite | disk/CPU (small here) |
| Pipeline | slowest stage | serial bottleneck |

## 4. Why 10× is not supported

* The model ceiling for a single shared prefix is `(P+U)/U` for many branches. With `P≈2U`, that is 3×, not 10×.
* Training ceiling is `1 − shared/total`; with realistic prefixes it is 50–70%, not 90%.
* Engine ceiling is set by unique verification; 10× would require not verifying unique candidates, which changes semantics.
* No GPU means we cannot exploit larger batches or faster kernels; the reported numbers are CPU-only and must not be extrapolated.

## 5. Theoretical vs measured summary

| Workload | Theoretical max | Measured | Gap explained by |
|---|---:|---:|---|
| 14-turn prefill tokens | ~4.2× | 4.20× | at ceiling |
| 14-turn prefill time | ~4.2× | 2.95× | per-call overhead |
| 8-branch batched decode | 2.4× (tokens) | 3.63× (wall) | batching amortizes overhead |
| 8-branch packed backward | 2.6× (tokens) | 5.03× | shared layers executed once |
| 40-task engine (mean) | ~2.5× | 1.145× | unique work + startup + hashing |
| 40-task engine (expensive third) | ~2.5× | 1.461× | same |
| Pipeline (real) | ~1.7× | 1.67× | at ceiling |

These are the honest ceilings. Where measurement is at the ceiling, further work on that layer will not help; effort must move to the next bottleneck.
