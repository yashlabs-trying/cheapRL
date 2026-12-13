# GPU readiness (Phase 5.16)

**Status: NOT RUN on a GPU.**
- This machine has no CUDA device (`torch 2.14.0+cpu`, Intel i5-1155G7).
- No rented GPU was used: that needs separate authorization.
- **No GPU optimization or GPU superiority is claimed anywhere in Phase 5.** The CPU results do not establish GPU behaviour.

**Runner:** `scripts/phase5/gpu_bench.py`. Raw: `results/phase5/gpu_readiness.json`.
- With no CUDA device, it records `NOT RUN` and exits 0.
- It adds no mandatory dependency: it imports only torch, transformers and cheapRL. vLLM is used only if it imports.

## What the runner measures on a CUDA machine

For each dtype (fp32, bf16, fp16), Qwen2.5-0.5B + LoRA r8 on q, k, v, o:

| measurement | how |
|---|---|
| rollout throughput | `sample_groups`, 8 prompts × G=8, 128 new tokens, T=1 |
| rollout peak VRAM | `torch.cuda.max_memory_allocated` |
| training tokens/s | packed loss + backward, one group (P=256, 8 × S=256) |
| packed-training speedup | packed vs independent loss, same group |
| chunked vs unchunked LM head | `chunk_bytes` 64 MiB (default) vs `None`, wall time and peak VRAM |
| attention kernel | `config._attn_implementation` as loaded (SDPA by default) |
| vLLM generation and LoRA sync | `scripts/phase5/vllm_lora.py prepare / run / compare`, if vLLM is importable |

**Not yet in the runner:**
- **Activation checkpointing:** reachable via `TrainConfig.activation_checkpointing`; add a row when a GPU is available.
- **Cache-memory savings and end-to-end training time:** run `scripts/phase5/e2e_p5.py` on the GPU host.

## Dtype smoke test (runs on any device; executed here on CPU)

Tiny Qwen2 with the **stock** RMSNorm; packed GRPO loss with forced 2-row chunking, then backward.

| dtype | loss finite | gradients finite | grad norm |
|---|---|---|---|
| fp32 | yes | yes | 0.4743 |
| bf16 | yes | yes | 0.4739 |
| fp16 | yes | yes | 0.4743 |

**Failure found and resolved:** the first smoke run gave non-finite fp16 gradients. The cause was the tests' fp64-oracle RMSNorm patch, which removes HF's fp32 upcast and overflows `x²` in fp16. It was not a cheapRL defect: a plain fp16 forward/backward with that patch reproduces the NaN, and the stock model gives finite gradients. The runner now uses the stock model.

The packed attention mask is built in the model's dtype using `finfo(dtype).min`. For bf16 and fp16 this was checked only on CPU.

## Compatibility notes (from code, not measured on GPU)

- **Loss:** `token_logprobs` upcasts logits to fp32 before log-softmax in every non-fp64 dtype, so the loss stays fp32 even for a bf16 or fp16 model.
- **Packed attention:** `pack_shared` passes a dense 4-D additive mask. With SDPA this disables the FlashAttention kernel and uses the memory-efficient or math kernel. On a GPU, a varlen FlashAttention path would be the known faster alternative. It is **not** implemented: it would be a GPU-only optional path to be justified by GPU measurements.
- **Rollout:** `sample_groups` allocates every buffer and its random generator on the model's device. Found while writing this report: it originally allocated on CPU and would have failed on CUDA. CPU results are unchanged (exactness tests rerun); CUDA execution is untested.
- **vLLM:** optional; see VLLM_REVERSE_ENGINEERING.md.
