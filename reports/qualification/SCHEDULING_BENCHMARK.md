# Scheduling benchmark

**Data**
- Raw: `results/qualification/sched_qual.json` (HF) and `results/qualification/vllm_qual.json` → `continuous_batching` (vLLM).
- Reproduce with `python scripts/qualification/qualify.py component sched` and `component vllm`.

**Workload**
- 32 requests, all arriving at t=0.
- Prompt lengths 16–511 and generation lengths 8–127 (seeded); 1,914 generated tokens are needed.
- Greedy decoding, EOS ignored.
- Qwen2.5-0.5B fp32, 4 threads.
- The identical token workload is defined in `sched_qual.py` and `vllm_qual.py`.

**Scope:** cheapRL has no general request scheduler. The affinity scheduler was removed in Phase 3 after measurement and is deliberately not restored. Its rollout batches one GRPO group at a time, with a shared prompt.

## Results (HF transformers, one run each)

| strategy | wall | useful tok/s | decode slots computed | wasted slots | p50 latency | p95 latency |
|---|---|---|---|---|---|---|
| FCFS sequential (batch 1) | 489.8 s | 3.91 | 1,914 | 0% | 234.4 s | 465.1 s |
| FCFS static batches of 8 | 365.5 s | 5.24 | 3,616 | 47.1% | 288.4 s | 365.5 s |
| **Length-aware batches of 8** | **248.3 s** | **7.71** | 2,320 | 17.5% | **153.5 s** | **248.3 s** |

**Findings**
- **Simplest competitive strategy:** sort by expected generation length, then use fixed batches. It is a one-line change, and it gives 1.97× the throughput of FCFS sequential and 1.47× FCFS static batching. p95 latency drops 47% against sequential.
- **Static FCFS batching:** it wastes 47% of decode slots, because each batch runs to its longest request. Most of its batching gain is eaten by that padding.
- **Continuous batching (vLLM):** see VLLM_COMPARISON.md. It removes padding waste entirely, but runs in a different engine and OS layer, so its absolute numbers are reported separately.

**Applying this to cheapRL:**
- Within a GRPO group, branches stop at different EOS points, so the same waste appears; Phase 3 found branches carry on until all are done.
- When several groups are batched, ordering prompts by expected length is the cheap lever.
- No general scheduler is recommended.

**Limitation:** one run per strategy, not the 5 repeats with confidence intervals the protocol asks for. Free system memory varied during the run. **PARTIAL.**
