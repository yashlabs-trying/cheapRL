# Scheduling benchmark

**Status: PARTIAL.** The run was still in progress when this report was committed.

## Workload

- 32 requests, all arriving at t=0.
- Prompt lengths 16–511, generation lengths 8–127.
- Defined identically (same seeded generator) in `scripts/qualification/sched_qual.py` (HF) and `vllm_qual.py` (vLLM).

## Strategies

| strategy | engine | notes |
|---|---|---|
| FCFS sequential | HF transformers | – |
| FCFS static batches of 8 | HF transformers | left-padded |
| Length-aware batches of 8 | HF transformers | sorted by (max_tokens, prompt length) |
| Continuous batching | vLLM CPU | – |

- **cheapRL has no scheduler.** The affinity scheduler was removed in Phase 3 after measurement and is deliberately not restored. Its rollout path is group-shared decoding: one group equals one batch.

## Results

- Throughput, p50/p95 latency and wasted decode slots: `results/qualification/sched_qual.json`.
- vLLM `continuous_batching`: `results/qualification/vllm_qual.json`.
- Both are written when the queue (`results/qualification/queue3.log`) finishes.
- Until then, every scheduling comparison is **UNTESTED**.

**Expected on first principles (not a measurement):** length-aware batching reduces padded decode slots compared with FCFS static batching. Continuous batching removes them entirely.
