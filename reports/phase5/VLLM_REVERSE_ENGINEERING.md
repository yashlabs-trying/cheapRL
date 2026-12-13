# vLLM reverse engineering and LoRA synchronization (Phase 5.3)

- **Source read:** vLLM `6bd44f0` (Apache-2.0).
- **Runtime:** vLLM 0.35.0+cpu in WSL (`~/vllm-qual/.venv`), with user-space `libnuma` from the Phase 4 setup.
- **Script:** `scripts/phase5/vllm_lora.py`.
- **Raw data:** `results/phase5/vllm_lora/{reference,vllm,compare}.json`.
- **vLLM stays optional:** it is not imported by `cheaprl/`, and no dependency was added.

## Mechanisms studied (code paths in vLLM `6bd44f0`)

| mechanism | where | what it means for RL rollouts |
|---|---|---|
| PagedAttention block table | `vllm/v1/core/kv_cache_manager.py`, `block_pool.py` | KV lives in fixed-size blocks, so G samples of one prompt share the prompt blocks by reference. This is the dedupe cheapRL's removed segkv hand-built, done generally. |
| automatic prefix caching | `block_pool.py` (hash of block tokens + parent) | Repeated prompts hit cached blocks with no API change. Phase 4 measured up to 9.3× vs no caching at N=32. |
| continuous batching scheduler | `vllm/v1/core/sched/scheduler.py` | Finished sequences free their slots each step. cheapRL's compaction captures the GRPO-relevant part: a synchronous group never admits new requests mid-batch. |
| `n` > 1 / parallel sampling | `vllm/v1/engine/parallel_sampling.py` | Fans one request out into n children that share the prefix. |
| LoRA serving | `vllm/lora/` (`worker_manager.py`, `punica_wrapper/punica_cpu.py`) | Adapters are keyed by `lora_int_id`; a new id loads a new adapter, and the LRU keeps up to `max_loras` adapters. A **CPU punica path exists**, so LoRA on CPU is supported (verified below). |
| weight sync for full fine-tuning | `collective_rpc` / `update_weights` (used by TRL and veRL) | Not tested: cheapRL trains LoRA only. |

## The policy-version protocol (implemented in the experiment, not in the package)

For each policy version v:
1. Export the LoRA weights as a PEFT adapter: 4.35 MB, 15–49 ms.
2. Submit requests with `LoRARequest(f"v{v}", lora_int_id=v + 1, path)`. A fresh id per version forces a load, so vLLM can never serve an adapter it cached for an older version.
3. With `max_loras=1`, the previous adapter is evicted.

**Stale-weight check (the spec's "never stale weights" rule).**
- The adapters differ by one small Adam step, so greedy *tokens* are identical across adjacent versions. Token equality therefore **cannot** detect staleness.
- **Log-probs can.** Each vLLM output was compared against the HF reference log-probs of every version:

| vLLM served version | vs HF v0 max / mean | vs HF v1 max / mean | vs HF v2 max / mean |
|---|---|---|---|
| v0 | **1.2e-5 / 1.3e-6** | 0.26 / 9.6e-3 | 0.23 / 1.3e-2 |
| v1 | 0.26 / 9.6e-3 | **1.5e-5 / 1.7e-6** | 9.3e-2 / 8.8e-3 |
| v2 | 0.23 / 1.3e-2 | 9.3e-2 / 8.8e-3 | **9.9e-6 / 1.7e-6** |

vLLM's log-probs match the **current** version (diagonal, about 1e-5, fp32 kernel noise) and are 3–4 orders of magnitude away from the previous one. Greedy tokens match HF in 12 of 12 requests.

**Verdict:** synchronization by a new adapter id per version is *correct* on CPU.

## Cost of synchronization (CPU, 4 prompts × ≤ 32 tokens, 91 generated tokens per request batch)

| measurement | value |
|---|---|
| engine start (LoRA enabled, eager) | 69.0 s, once |
| base model, warm request | 6.35 s |
| LoRA request, first after a version change (load + run) | 11.4 / 9.2 / 19.3 s |
| LoRA request, warm, same version | 13.2 / 10.1 / 11.0 s |
| sync overhead = first − warm | −1.9 / −0.8 / +8.3 s, i.e. **within noise at this scale** |
| adapter export (host) | 15–49 ms |

Interpretation:
- Loading a rank-8 adapter for a 0.5B model is cheap: sub-second, hidden in run-to-run noise.
- **The LoRA compute path itself costs about 1.6–2× over the base model on CPU** (10–13 s vs 6.35 s), because punica CPU kernels apply the adapter per token. A server-side merge would avoid that, but vLLM does not merge LoRA into base weights.
- At this size, vLLM-with-LoRA is therefore *not* faster than cheapRL's own batched rollout. cheapRL generated 91 tokens for 4 short prompts in about the same time class (8–12 tok/s in END_TO_END_COMPARISON), with no 69 s engine start and no second copy of the weights in memory.

## Decision

- **vLLM stays an optional external backend.** It is correct with per-version adapter ids, so it is usable for large models or GPU rollouts where continuous batching and PagedAttention matter. On this CPU at 0.5B it gives no throughput benefit and costs about 2.3 GB of extra memory.
- **Not implemented in the package:** no vLLM client code was added to `cheaprl/`. A future adapter must use the fresh-id-per-version protocol and the log-prob stale check above. The spec forbids treating an untested synchronization path as implemented.
- **Not tested:** full-weight sync (`update_weights` / NCCL), GPU LoRA kernels, and `n > 1` parallel sampling with LoRA.
