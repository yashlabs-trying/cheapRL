# Transformers comparison

Runtime: transformers 5.17.0 (installed). Source was read at clone `228fb45`. All measurements: Qwen2.5-0.5B fp32, CPU, 4 threads.

## Cache strategies on the shared-prefix group workload

Full tables are in KV_CACHE_BENCHMARK.md.

| strategy | prefix stored | fork cost | best at | weakness |
|---|---|---|---|---|
| `DynamicCache`, prompt repeated N times (default batched generate) | N copies, prefilled N times | 0 | nothing | N× prefill: 4–25× slower and up to 3.4× peak memory |
| `DynamicCache` + `batch_repeat_interleave` (documented prefix reuse) | N copies (one prefill) | 0.3–0.9 s | **fastest in 5 of 8 configs** | KV is 3–11× ideal |
| `StaticCache` filled from one prefill (strongest preallocated option) | N copies in [N, H, P+S, D] | 0.5–1.6 s | low sharing (2,32,128) | slower decode than dynamic here (no compile on CPU) |
| cheapRL `SegmentedCache` | **1 copy** (within 2% of ideal) | 1–50 ms | N=32; P=2048 | Python per-token loop; 2.6× slower at low sharing |

## Training forward

- **Transformers:** no built-in shared-prefix packing for causal-LM training; padding is the default. TRL's training pass repeats the prompt per completion.
- **cheapRL dense packing:**
  - **Speed:** 2.2× faster than the per-sequence update on identical samples in the e2e run (5.5 s vs 12.3 s). Phase 3 measured 3–9× against independent.
  - **Correctness:** exact to fp64 (MATHEMATICAL_CORRECTNESS).

## Verdict

**KV cache:**
- cheapRL is **equivalent-to-inferior in speed** to Transformers' documented prefix reuse.
- It is **superior in KV bytes**, but that does not translate into process memory at this model size.

**Packed training:** cheapRL is superior; Transformers offers no equivalent.

**Recommendation:** for rollouts, cheapRL should benchmark switching its decode loop to `DynamicCache.batch_repeat_interleave` plus batched decode, and keep `SegmentedCache` only where KV memory is the binding constraint, i.e. long prompts or large N. That is a simplification, not a feature.
