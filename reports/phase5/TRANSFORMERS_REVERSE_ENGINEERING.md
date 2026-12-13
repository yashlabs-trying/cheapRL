# Transformers reverse engineering (Phase 5.4)

**Source read:** Transformers `228fb45` (Apache-2.0); the installed runtime is 5.17.0. No code was copied. cheapRL calls only the public cache and model APIs listed below.

## What was learned, and how it was used

| mechanism (file) | behaviour | consequence for cheapRL |
|---|---|---|
| `DynamicCache.batch_repeat_interleave` (`cache_utils.py`) | repeats every layer's K/V along the batch dimension in place | **Adopted.** Prefill each prompt once, then fork G branches. Phase 4 measured this path faster than cheapRL's own segmented KV in 5 of 8 configs. |
| `DynamicCache.batch_select_indices` | keeps the selected batch rows in every layer | **Adopted** for finished-row compaction: 1.66–1.89× tok/s on EOS workloads. |
| `logits_to_keep` (Qwen2 `forward` → `slice_logits_to_keep`) | the LM head is applied only to the last k positions | **Adopted** in the rollout prefill. Without it the prefill materializes n·L·151,936 fp32 logits, measured at about 700 MB extra RSS at 8 prompts. |
| explicit `position_ids` with a 2-D `attention_mask` | left padding keeps correct RoPE positions | Used. Padded and unpadded prefill agree to 3–6e-5 in the logits, with identical argmax. |
| 4-D additive `attention_mask` (`masking_utils`) | a float mask in the model's dtype is passed straight to SDPA | Used by the packed loss (shared prompt, sibling-isolated responses). Exact: sibling Δ = 0.0. It disables FlashAttention kernels on GPU (GPU_READINESS.md). |
| `generation_config.json` of Qwen2.5-Instruct | `repetition_penalty=1.1`, `top_k=20`, `top_p=0.8`, `temperature=0.7` | **Pitfall found.** `generate()` applies the repetition penalty even when `do_sample=False`. A greedy check against `generate()` must pass `repetition_penalty=1.0, top_k=None, top_p=None, temperature=None`. GRPO behaviour log-probs must come from the distribution actually sampled, so cheapRL never routes sampling through `generate()`'s processors. |
| `StaticCache` | preallocates [batch, heads, max_len, dim] | Not adopted. Phase 4 found it slower than dynamic prefix reuse on CPU and duplicating the prefix per branch. |
| `generate()` continuous batching / `generate_batch` | request-level scheduling for serving | Not adopted. GRPO batches are synchronous groups, and compaction captures the measured waste (finished rows). |
| gradient checkpointing (`gradient_checkpointing_enable(use_reentrant=False)`) | recomputes each decoder layer in backward | Exposed as `TrainConfig.activation_checkpointing`. Measured in CHUNKED_LOSS.md and MEMORY_OPTIMIZATION.md. |

## Per-token Python loop: replaced

Phase 4's decode loop (F-13) made one model call per token per group, with per-element Python work. Phase 5 makes one batched model call per token for all n·G rows, with vectorized sampling and log-prob gathering.

Measured gain: 2.1–2.6× at 4–8 groups per batch (ROLLOUT_OPTIMIZATION.md).

## segkv break-even (answered from measurements)

The segmented KV deduplicates the shared prompt instead of copying it G times.

| measurement (Phase 4 KV_CACHE_BENCHMARK, CPU, 0.5B fp32) | segkv | HF prefix reuse |
|---|---|---|
| faster at | N=32 (P=512), N=8 (P=2,048) | 5 of 8 other configs, incl. all P ≤ 512 with N ≤ 16 |
| process-memory saving | ≤ 4.5% | — |

The prompt-KV copy costs P · n · G · 24.6 KB. Break-even arrives only when that copy is comparable to the model's 2.3 GB working set: roughly P·G ≳ 16k tokens per prompt.

GRPO prompts in this project are 60–130 tokens with G ≤ 8, so P·G ≤ 1k. That is more than an order of magnitude below break-even, so segkv was removed. If long-context agent prompts (P ≥ 2k) with G ≥ 16 become the workload, re-measure. The Phase 4 implementation is preserved in `scripts/phase5/_phase4_segkv.py`.
