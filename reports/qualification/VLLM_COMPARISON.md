# vLLM comparison

**Status: PARTIAL.** No vLLM performance number is claimed in this report.

## Installation

| item | value |
|---|---|
| package | vLLM `0.35.0+cpu` wheel (repo commit `6bd44f0`) |
| environment | WSL2 Ubuntu (kernel 6.18), Python 3.12 venv `~/vllm-qual/.venv` |
| torch | 2.14.0+cpu |
| CPU features | AVX-512 / VNNI available |
| blocker found | the documented `manylinux_2_34` asset returns 404; the `manylinux_2_39` asset works |
| install log | `competitors/vllm_install.log` |

## Benchmark definition

Script: `scripts/qualification/vllm_qual.py`.

- **Prefix caching:** on vs off, on the identical shared-prefix workload used by `kv_qual.py` (same seeded prompt tokens, greedy, EOS ignored).
- **Precision:** fp32, matching the HF runs.
- **Repeats:** 3 per config (cold + 2 warm). With prefix caching on, the prefix cache is reset before each repeat.
- **Continuous batching:** the 32-request scheduling workload.
- **Threads:** `VLLM_CPU_OMP_THREADS_BIND=0-3`, i.e. 4 threads like the HF runs.
- **KV space:** `VLLM_CPU_KVCACHE_SPACE=2`.

## Status of the run

- The run was queued after the scheduling benchmark (`results/qualification/queue3.log`) and had not finished when this report was committed.
- Raw output goes to `results/qualification/vllm_qual.json`. It includes per-config token outputs, for greedy agreement against the HF reference.
- Until that file exists and is reviewed, every vLLM row in the scorecard is **UNTESTED**.

## Caveat: memory is not comparable

WSL2 runs in a separate VM. vLLM's process-tree RSS is therefore not comparable with Windows working-set numbers; compare only time and tokens.
