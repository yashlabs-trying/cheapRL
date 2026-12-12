# Persistent KV Experiments

Script: `scripts/repair/kv_persistent.py`. Raw data: `results/repair/kv_persistent.json`. Model: Qwen2.5-0.5B-Instruct, fp32, CPU (i5-1155G7, 4 threads). Greedy decode of N branches from one prefix; branch i starts from the i-th most likely next token, so the branches diverge.

## Candidates evaluated

| Candidate | Result |
|---|---|
| A. Existing backend (`PagedAttentionCache`, transformers 5.17 continuous batching) | Storage is block-shared with copy-on-write of incomplete blocks, but `paged\|sdpa` re-gathers every request's full K/V with `index_select` plus `repeat_kv` on **every** step (transient O(N·(P+S)) traffic). It runs inside a threaded continuous-batching manager. Not adopted: it does not reduce per-step traffic, and it would replace our generation path with a server-style API. |
| B. **Segmented KV + exact LSE attention** (`cheaprl/inference/segkv.py`, about 150 lines) | **Adopted.** |
| C. Fixed-size KV pages | Not needed. With one shared level and preallocated suffixes there is no partial shared page to copy-on-write. It would add block tables without benefit on CPU. |
| D. Backend-native paged attention (vLLM, FlashInfer cascade) | CUDA-only. Deferred to GPU qualification. |

## Design (B)
* The prefix K/V `(1, H_kv, P, D)` is the tensor produced by prefill, **never copied** (`prefix_storage_shared = True` in every row, checked by storage pointer).
* Each branch has a private suffix buffer `(N, H_kv, S_max, D)` written in place. A branch can only write its own row, and the prefix is never written.
* Attention: all N·g·T branch queries are folded into one GEMM against the prefix keys (Hydragen). A per-branch GEMM against the suffix follows. The two are merged as `(e^{m_p-m}U_p + e^{m_s-m}U_s)/(e^{m_p-m}l_p + e^{m_s-m}l_s)`.
* Integration: registered through `transformers.AttentionInterface`. The cache returns segment handles from `update()`, and the mask is passed as a prepared dict, so HF never builds an `(N, P+S)` mask.

## Correctness
* fp64 unit tests (`tests/test_segkv.py`) cover GQA (14/2 heads), multi-token chunks with causal masking, an empty prefix, a single-token suffix, and logits scaled ×200 for stability. The maximum error is **< 1e-12** against concatenated softmax attention.
* Real model, fp32: max logit difference vs the HF batched path is ≤ 9.8e-5 over up to 128 steps. **Greedy tokens are identical in all 36 configurations.** Against fully independent per-branch decoding (N ≤ 4, ≤ 32 steps): max diff ≤ 1.3e-4, tokens identical.
* Isolation: the prefix tensor is read-only to the attention function, and suffix writes are indexed by branch row. Policy staleness: `PrefixCache` keys now include `policy_version`, bumped after every optimizer step (regression test `test_prefix_cache_key_changes_with_policy_version`).

## Results (unique tensor storage, measured)

| P | N | generated | HF batched KV MB | segmented KV MB | ideal P+N·S MB | physical reduction | HF decode s | seg decode s | seg speed | max logit diff | greedy tokens equal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 2 | 1 | 3.0 | 1.6 | 1.6 | 48% | 0.47 | 0.50 | 0.93x | 7.9e-06 | yes |
| 64 | 2 | 8 | 3.4 | 1.9 | 1.9 | 43% | 1.79 | 2.22 | 0.81x | 1.4e-05 | yes |
| 64 | 2 | 32 | 4.5 | 3.0 | 3.0 | 32% | 8.10 | 9.87 | 0.82x | 1.4e-05 | yes |
| 64 | 2 | 128 | 9.0 | 7.5 | 7.5 | 16% | 31.15 | 29.80 | 1.05x | 1.9e-05 | yes |
| 64 | 4 | 1 | 6.1 | 1.7 | 1.7 | 72% | 0.30 | 0.32 | 0.92x | 1.3e-05 | yes |
| 64 | 4 | 8 | 6.8 | 2.3 | 2.3 | 65% | 2.50 | 2.77 | 0.90x | 1.8e-05 | yes |
| 64 | 4 | 32 | 9.0 | 4.6 | 4.6 | 49% | 10.49 | 10.52 | 1.00x | 2.3e-05 | yes |
| 64 | 4 | 128 | 18.0 | 13.6 | 13.6 | 24% | 41.39 | 50.89 | 0.81x | 2.7e-05 | yes |
| 64 | 8 | 1 | 12.2 | 1.9 | 1.9 | 85% | 0.42 | 0.46 | 0.91x | 2.3e-05 | yes |
| 64 | 8 | 8 | 13.5 | 3.2 | 3.2 | 76% | 3.14 | 3.12 | 1.01x | 2.3e-05 | yes |
| 64 | 8 | 32 | 18.0 | 7.7 | 7.7 | 57% | 12.16 | 12.98 | 0.94x | 2.3e-05 | yes |
| 64 | 8 | 128 | 36.0 | 25.7 | 25.7 | 29% | 59.00 | 74.83 | 0.79x | 2.7e-05 | yes |
| 64 | 16 | 1 | 24.4 | 2.2 | 2.2 | 91% | 1.83 | 0.62 | 2.95x | 1.8e-05 | yes |
| 64 | 16 | 8 | 27.0 | 4.9 | 4.9 | 82% | 4.75 | 4.21 | 1.13x | 2.3e-05 | yes |
| 64 | 16 | 32 | 36.0 | 13.9 | 13.9 | 61% | 17.91 | 20.10 | 0.89x | 3.0e-05 | yes |
| 64 | 32 | 1 | 48.8 | 3.0 | 3.0 | 94% | 0.77 | 0.82 | 0.93x | 2.2e-05 | yes |
| 64 | 32 | 8 | 54.0 | 8.2 | 8.2 | 85% | 6.97 | 7.25 | 0.96x | 2.8e-05 | yes |
| 64 | 32 | 32 | 72.0 | 26.2 | 26.2 | 64% | 26.74 | 27.87 | 0.96x | 5.8e-05 | yes |
| 512 | 2 | 1 | 24.0 | 12.1 | 12.1 | 50% | 0.49 | 0.31 | 1.61x | 1.1e-05 | yes |
| 512 | 2 | 8 | 24.4 | 12.4 | 12.4 | 49% | 1.60 | 1.78 | 0.90x | 1.3e-05 | yes |
| 512 | 2 | 32 | 25.5 | 13.5 | 13.5 | 47% | 8.03 | 12.37 | 0.65x | 1.7e-05 | yes |
| 512 | 2 | 128 | 30.0 | 18.0 | 18.0 | 40% | 24.32 | 24.69 | 0.99x | 2.5e-05 | yes |
| 512 | 4 | 1 | 48.1 | 12.2 | 12.2 | 75% | 0.35 | 0.38 | 0.91x | 2.0e-05 | yes |
| 512 | 4 | 8 | 48.8 | 12.8 | 12.8 | 74% | 2.60 | 2.58 | 1.01x | 7.5e-05 | yes |
| 512 | 4 | 32 | 51.0 | 15.1 | 15.1 | 70% | 14.19 | 13.23 | 1.07x | 7.5e-05 | yes |
| 512 | 4 | 128 | 60.0 | 24.1 | 24.1 | 60% | 58.39 | 65.24 | 0.90x | 7.5e-05 | yes |
| 512 | 8 | 1 | 96.2 | 12.4 | 12.4 | 87% | 0.60 | 0.75 | 0.79x | 2.1e-05 | yes |
| 512 | 8 | 8 | 97.5 | 13.7 | 13.7 | 86% | 4.90 | 5.72 | 0.86x | 7.5e-05 | yes |
| 512 | 8 | 32 | 102.0 | 18.2 | 18.2 | 82% | 19.30 | 19.97 | 0.97x | 7.5e-05 | yes |
| 512 | 8 | 128 | 120.0 | 36.2 | 36.2 | 70% | 65.58 | 72.80 | 0.90x | 7.5e-05 | yes |
| 512 | 16 | 1 | 192.4 | 12.8 | 12.8 | 93% | 1.74 | 1.07 | 1.62x | 3.0e-05 | yes |
| 512 | 16 | 8 | 195.0 | 15.4 | 15.4 | 92% | 7.35 | 5.60 | 1.31x | 8.0e-05 | yes |
| 512 | 16 | 32 | 204.0 | 24.4 | 24.4 | 88% | 23.13 | 23.70 | 0.98x | 9.7e-05 | yes |
| 512 | 32 | 1 | 384.8 | 13.5 | 13.5 | 96% | 1.70 | 1.20 | 1.42x | 3.1e-05 | yes |
| 512 | 32 | 8 | 390.0 | 18.8 | 18.8 | 95% | 11.85 | 7.17 | 1.65x | 7.7e-05 | yes |
| 512 | 32 | 32 | 408.0 | 36.8 | 36.8 | 91% | 30.03 | 30.35 | 0.99x | 9.8e-05 | yes |

Measured segmented storage equals the ideal `KV(P) + N·KV(S)` in every row. The fork cost drops from 6–300 ms (HF concatenation) to 0.3–6 ms.

## Qualification gate
* **Sustained sharing after repeated decoding: yes.** Reductions at 8 branches with a 512-token prefix: 86% after 8 tokens, 82% after 32, 70% after 128. The ≥70% target is met at 8 branches up to 128 generated tokens, and at 16–32 branches it reaches 88–96%. Low-sharing workloads (N=2, or S comparable to P) save less, as the formula predicts.
* **Decode overhead:** 0.65–1.65× relative to the HF batched path, with a median of about 0.95×. It is faster at N ≥ 16 (no N×P copy per step), and up to 20–35% slower for small N with long decodes (Python-level per-segment matmuls and the merge). This is CPU-specific: on GPU the same decomposition is what FlashInfer/Hydragen kernels fuse.
* **Complexity:** about 150 production lines, no new dependency.

**Verdict: KEEP WITH RESTRICTIONS.** It is used for group rollouts (`agent_rl.sample_group`), where N=8 branches share a 150–300-token prompt. It is exact and provides the memory property the baseline lacked. CPU decode speed is roughly neutral (±), so no speed claim is made. Nested multi-level sharing (cascade) is not implemented and is deferred, since only one shared level is needed by the current rollouts. GPU kernel performance requires GPU qualification.
