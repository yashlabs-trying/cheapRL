# KV-cache benchmark: shared-prefix group decoding

**Data**
- Raw: `results/qualification/kv_rows.jsonl` (35 rows, 0 failures).
- Table: `results/qualification/tables.md`.
- Reproduce with `python scripts/qualification/kv_qual.py sweep` (resumable), or one cell with `kv_qual.py one N,P,S method`.

**Setup**
- Model: Qwen2.5-0.5B-Instruct (`7ae5576`), fp32, CPU, 4 threads, greedy decoding.
- Workload: N branches share a random P-token prompt; each appends one distinct token and decodes S tokens.
- Process isolation: each (config, method) runs in a fresh process, so peak memory is clean.
- Repeats: 1 cold run plus 1 warm run (warm median reported). The order of the 35 jobs was randomized (seed 7).
- vLLM prefix caching is in VLLM_COMPARISON.md.

**Matrix (time-boxed; see FAILURE_ATLAS #17)**

| sweep | fixed | values |
|---|---|---|
| group size | P=512, S=32 | N = 4, 8, 16, 32 |
| prompt length | N=8, S=32 | P = 128, 512, 2048 (plus P=1024 for hf_dynamic only) |
| continuation length | N=8, P=512 | S = 8, 32 |
| low sharing | – | (N=2, P=32, S=128) |

- **Sampling-distribution comparison: UNTESTED.** Only greedy decoding was measured.

## Correctness

- **Batch-1 reference:** every method matches a batch-1, one-branch-at-a-time reference token-for-token (100% token agreement, 6/6 sequences) on both reference configs, (4,512,32) and (2,32,128).
- **Determinism:** outputs were identical across cold and warm repeats in all 35 rows.
- **Prefix immutability and branch isolation:** proven exactly in the training path (sibling change → Δ = 0.0, MATHEMATICAL_CORRECTNESS.md). Here they are implied by every branch matching its solo reference.
- **Adapter-version keying:** the prefix-KV key includes `policy_version` (FULL_SOURCE_AUDIT, verified clean).

## KV memory: physical cache bytes

| config (N, P, S) | ideal shared | cheapRL segkv | HF DynamicCache (prompt ×N) | HF prefix reuse (`batch_repeat_interleave`) | HF StaticCache | cheapRL saving vs HF |
|---|---|---|---|---|---|---|
| 4, 512, 32 | 15.1 MB | 15.2 | 51.1 | 51.1 | 51.1 | 70% |
| 8, 512, 32 | 18.2 | 18.4 | 102.2 | 102.2 | 102.2 | 82% |
| 16, 512, 32 | 24.4 | 24.8 | 204.4 | 204.4 | 204.4 | 88% |
| 32, 512, 32 | 36.8 | 37.5 | 408.8 | 408.8 | 408.8 | 91% |
| 8, 2048, 32 | 54.2 | 54.4 | 390.2 | 390.2 | 390.2 | 86% |
| 8, 128, 32 | 9.2 | 9.4 | 30.2 | 30.2 | 30.2 | 69% |
| 2, 32, 128 | 6.8 | 6.8 | 7.5 | 7.5 | 7.5 | 9% |

- **cheapRL is within 1–2% of the ideal.** The excess is unused tail capacity in its suffix buffers.
- **Transformers duplicates the prefix in every documented path.** `batch_repeat_interleave` materializes N copies, and StaticCache is allocated as [N, H, P+S, D].

## Does the KV saving show in process memory?

The comparison below uses peak working set.

| config | cheapRL | HF prefix reuse | HF StaticCache reuse | HF dynamic (prompt ×N) |
|---|---|---|---|---|
| 8, 512, 32 | 2,731 MB | 2,766 | 2,760 | 4,960 |
| 16, 512, 32 | 2,744 | 2,764 | 2,768 | 6,942 |
| 32, 512, 32 | 2,757 | 2,886 | 3,094 | 9,467 |
| 8, 2048, 32 | 3,670 | 3,676 | 3,676 | 5,321 |

The fp32 model alone is 2,323 MB of RSS.
- **Against prefix reuse, the KV saving barely reaches process memory:** −0.2% to −4.5%. At this model size the cache is small next to the model and transient activations.
- **The large process-level saving (45–71%) is against the naive baseline.** It comes from not prefilling the prompt N times; prefill activations for N×P tokens dominate. Transformers' documented prefix reuse captures the same benefit.

## Speed

Warm wall-clock seconds for the whole group (prefill + fork + decode).

| config | cheapRL segkv | HF prefix reuse | HF StaticCache reuse | HF dynamic |
|---|---|---|---|---|
| 4, 512, 32 | 21.2 | **15.5** | 18.5 | 32.8 |
| 8, 512, 32 | 26.8 | **26.5** | 35.0 | 58.9 |
| 16, 512, 32 | 23.1 | **15.5** | 36.3 | 122.1 |
| 32, 512, 32 | **27.3** | 28.5 | 50.2 | 220.3 |
| 8, 2048, 32 | **39.1** | 56.8 | 62.1 | 689.5* |
| 8, 128, 32 | 19.8 | **10.6** | 22.2 | 26.8 |
| 8, 512, 8 | 14.0 | **6.3** | 7.3 | 67.4 |
| 2, 32, 128 | 62.0 | 23.5 | **19.3** | 30.8 |

\* The run had 533 MB of free system memory; the time is inflated by paging. Free memory varied between 0.5 and 6.3 GB across rows because of other applications on the host (recorded per row as `sys_avail_mb`), so single-run timings carry about ±30% noise.

**Fork latency** (creating per-branch state from the shared prefix):

| method | fork latency |
|---|---|
| cheapRL | 1–50 ms (allocates suffix buffers only) |
| HF prefix reuse | 0.3–0.9 s (copies the prefix N times) |
| StaticCache | 0.5–1.6 s |

**Verdict on speed:**
- cheapRL beats naive HF batching everywhere it shares a prefix: 1.5–17×.
- It is **not faster than Transformers' documented prefix reuse**. That path is faster in 5 of 8 configs; cheapRL wins only at the largest sharing (N=32, and P=2048).
- **Low sharing:** at (2,32,128) cheapRL is 2.6× slower. Its per-token Python decode loop (`segkv.decode_branches`; FULL_SOURCE_AUDIT F-13) costs more than the KV it saves.

## Conclusions

| claim | verdict |
|---|---|
| Physical KV dedupe (70–91% at N ≥ 4) | **Reproduced.** Phase 3 reported 70–96%. |
| Greedy outputs identical to reference | **Reproduced.** |
| KV saving yields process-memory saving vs the strongest Transformers alternative | **Not material at 0.5B fp32** (≤ 4.5%). It would matter for larger caches: longer prompts, more branches, or bigger models. |
| Faster than Transformers | **No.** Slower than `batch_repeat_interleave` prefix reuse in most configs. Faster only at N=32 and P=2048. |
