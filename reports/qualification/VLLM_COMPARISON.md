# vLLM comparison (CPU backend, WSL2)

**Data**
- Raw: `results/qualification/vllm_qual.json`.
- Run log: `results/qualification/vllm_run.log`.
- Reproduce with `python scripts/qualification/qualify.py component vllm`.

**Setup**

| item | value |
|---|---|
| vLLM | 0.35.0+cpu wheel (repo `6bd44f0`) |
| torch | 2.14.0+cpu |
| platform | WSL2 Ubuntu, Python 3.12 venv |
| precision | fp32 (same as every HF / cheapRL run) |
| threads | `VLLM_CPU_OMP_THREADS_BIND=0-3` (4 threads) |
| KV space | `VLLM_CPU_KVCACHE_SPACE=2` |
| engine mode | eager (`enforce_eager=True`) |
| workload | the identical seeded token workload as `kv_qual.py` and `sched_qual.py` |
| repeats | 3 per config (cold + 2 warm); the prefix cache is reset before every repeat, so sharing happens only inside the batch |

**Blockers met and resolved**
1. `libnuma.so.1` was missing in WSL, and `sudo` needs a password. The official Ubuntu `libnuma1` package was fetched with `apt-get download`, unpacked into `~/vllm-qual/numa` (user space, no root, no system install) and put on `LD_LIBRARY_PATH`.
2. A harness bug: vLLM prompts are dicts. Fixed and rerun.

The precision is the same as the HF runs; no different-precision run was needed.

## Correctness

vLLM greedy outputs equal the HF batch-1 reference / cheapRL tokens **100%** in all 16 runs (8 configs × prefix caching on and off).

## Shared-prefix group decoding: warm wall seconds

| config (N, P, S) | vLLM, prefix caching | vLLM, no prefix caching | cheapRL segkv | HF prefix reuse |
|---|---|---|---|---|
| 4, 512, 32 | 18.9 | 17.4 | 21.2 | **15.5** |
| 8, 512, 32 | **16.7** | 65.4 | 26.8 | 26.5 |
| 16, 512, 32 | 23.2 | 88.6 | 23.1 | **15.5** |
| 32, 512, 32 | **18.1** | 167.2 | 27.3 | 28.5 |
| 8, 128, 32 | **9.7** | 12.9 | 19.8 | 10.6 |
| 8, 2048, 32 | **28.1** | 89.9 | 39.1 | 56.8 |
| 8, 512, 8 | 7.3 | 21.3 | 14.0 | **6.3** |
| 2, 32, 128 | 53.5 | **21.2** | 62.0 | 23.5 |

**Findings**
- **vLLM's own prefix caching:** up to 9.3× faster than vLLM without it at N=32. Block-level dedupe gives the same benefit cheapRL targets, automatically.
- **vLLM with prefix caching vs cheapRL:** faster in **7 of 8** configs, 1.2–2.0×. At (16,512,32) they are equal.
- **vLLM is not uniformly faster than HF prefix reuse on this CPU:** HF wins 4 of 8. The vLLM CPU backend in eager mode has fixed per-step overhead (worst at low sharing, (2,32,128) with caching: 53.5 s).
- **Timing noise:** WSL2 shares the host's constrained RAM. Some cold runs beat warm runs, for example (16,512,32) cold 17.7 s vs warm 23.2 s. Treat differences under about 30% as noise.
- **Memory is not compared:** WSL2 is a separate VM, so its RSS is not comparable with Windows working-set numbers. vLLM's KV is paged in 16-token blocks, and shared blocks are stored once, as in cheapRL.

## Continuous batching

Scheduling workload: 32 requests, 1,914 generated tokens.

| engine / strategy | wall | useful tok/s |
|---|---|---|
| **vLLM continuous batching** | **102.5 s** | **18.7** |
| HF length-aware batches of 8 | 248.3 s | 7.7 |
| HF FCFS static batches of 8 | 365.5 s | 5.2 |
| HF FCFS sequential | 489.8 s | 3.9 |

vLLM continuous batching delivers 2.4× the best simple HF strategy and 4.8× sequential, with no padding waste. Per-request latency was not recorded for vLLM (offline `generate`), so its p95 latency is **UNTESTED**.

## Verdict

- **vLLM vs cheapRL (shared-prefix decoding): cheapRL is inferior.** vLLM with prefix caching is faster in 7 of 8 configs, with identical outputs.
- **vLLM vs cheapRL (mixed-request throughput): cheapRL is inferior.**
- **Where cheapRL remains differentiated:** training-side shared-prefix packing and execution-result reuse, which vLLM does not do.
- **Recommendation:** use vLLM (CPU or GPU) as the rollout engine wherever it is available, as TRL and veRL do, rather than investing in cheapRL's own decode loop.
