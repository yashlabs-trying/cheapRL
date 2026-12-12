# Memory and CPU profile

## Host

| item | value |
|---|---|
| CPU | Intel i5-1155G7 (4C / 8T, AVX-512 / VNNI) |
| RAM | 15.7 GB total; **1–6 GB free during the runs** (other user applications held the rest; recorded per row) |
| OS / power | Windows 11 26300, power plan "Balanced" (no thermal or power telemetry available without admin tools; **thermal state UNTESTED**) |
| software | Python 3.13.15, torch 2.14.0+cpu (MKL, mkldnn), transformers 5.17.0 |
| threads | 4 (start configuration) |

**Thread-count sweep: UNTESTED (time-boxed).** All measurements use 4 threads. `QUAL_THREADS` is honoured by every script.

## Tools used

- **PyTorch profiler:** attention profiles; Chrome traces in `results/qualification/trace_*.json`.
- **psutil process monitoring:** RSS, peak working set and system-available memory, per stage and per row.
- **Process isolation:** one process per benchmark cell, so peak values are clean.
- **cProfile of the full pipeline: UNTESTED.** Stage timers in `grpo_freetext.py` replace it for the e2e breakdown.

## Memory facts

| item | measured |
|---|---|
| fp32 model resident | 2,323 MB RSS |
| trunk activations for backward (LoRA) | ≈ 1.7–2.0 MB per token |
| full-vocabulary logits | 0.58 MB per scored token (fp32), ×≈4 with temperature copy, exp buffers and gradient |
| KV cache, 0.5B fp32 | 12 KB per token |
| HF naive batched prefill, N×P tokens | peak working set up to 9.5 GB at N=32, P=512 |

## Ranked bottleneck report (cheapRL GRPO step on this CPU)

| rank | bottleneck | share / evidence | lever |
|---|---|---|---|
| 1 | Rollout decoding: per-token Python loop, one HF forward per step | 76% of e2e training wall (89.4 of 117.9 s); 5.95 tok/s | Larger decode batches across groups; or an inference engine (vLLM CPU, see VLLM_COMPARISON) for rollouts |
| 2 | Reward verification: WSL sandbox start-up of about 1.4 s per call | 19% of e2e wall | Batch all G answers of a group into one sandbox invocation (one bwrap per answer inside one `wsl` call) |
| 3 | Matmul compute in training (MLP > attention) | `aten::mm` 68% of training CPU; attention ≤ 15% | Nothing cheap on CPU; bf16 / AMX hardware not present |
| 4 | Memory at large groups: trunk activations plus logits | (8,256,256) infeasible unchunked | Chunked loss (measured −13% peak at S=64; makes S=256 feasible) plus trunk checkpointing |
| 5 | Model load / first import | 54–74 s under memory pressure | Keep one process alive across runs |

The tree path, the trajectory tree and the scheduler are **not** bottlenecks; they are overhead (FULL_SOURCE_AUDIT).
