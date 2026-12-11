# cheapRL

**Compute once. Branch intelligently. Reuse safely. Learn efficiently.**

A branch-aware agent training engine built from scratch, with a mathematically verified shared-prefix training path and a portable environment/artifact reuse layer.

This is a research-grade local implementation. It is **not** a wrapper around [ForkRL](https://github.com/WukLab/ForkRL), and it does not claim ForkRL's published speedups. ForkRL requires a patched Linux kernel + CRIU + btrfs + root, so a direct comparison on this Windows/CPU host is **BLOCKED**; the audit and the reasons are in [`reports/UPSTREAM_REVERSE_ENGINEERING.md`](reports/UPSTREAM_REVERSE_ENGINEERING.md).

## What is here

| Layer | What it does |
|---|---|
| `cheaprl/trajectory` | Immutable execution tree: fork, append, snapshot, restore, resolve, invalidate, verify, release. Content-derived node ids, refcounts, strict invariants. |
| `cheaprl/artifacts` | Content-addressed blob store + dependency-aware tool/build/test/experiment cache. Corrupt artifacts become misses. Mutating/nondeterministic ops are never reused. |
| `cheaprl/inference` | Fork-aware KV prefix cache on a real local Qwen2.5-0.5B, three prompt strategies, batched branch decode. |
| `cheaprl/training` | Tree-packed shared-prefix training with fp64 gradient-equivalence proof, reference GRPO, logged logprobs, dependency-free LoRA, end-to-end RL demo. |
| `cheaprl/environments` | In-memory COW environment, isolated filesystem snapshots, Docker detection, honest probes for CRIU/Firecracker/os4agent. |
| `cheaprl/scheduling` | Bounded asynchronous pipeline with backpressure, cancellation, policy-version rejection. |
| `cheaprl/benchmarks` | 100 real engineering tasks + 30-task real-model agent evaluation + real LoRA GRPO. |

## Measured results (CPU, no GPU, $0)

| Result | Number | Evidence |
|---|---|---|
| Prefill tokens, 14-turn dialogue | 2382 → 567 (**−76.2%**); 32.1 s → 10.9 s | `results/ablations.json` |
| Batched decode, 8 branches | 1.642 s → 0.452 s (**3.63×**) | `results/ablations.json` |
| Packed training tokens, 8 branches | 180 → 68 (**−62.2%**); backward **5.03×** | `results/gradient_equivalence.json` |
| Gradient equivalence (fp64, 2–32 branches) | max abs error **2.1e-14**, loss diff **0** | `results/gradient_equivalence.json` |
| Engine, 40-task interleaved | 283.3 s → 230.9 s (**−18.5%**); expensive third **1.46×** | `results/interleaved.json` |
| Warm cache, 100 tasks | 734.8 s → 86.2 s (**95.8% hit rate**) | `results/engine_summary.json` |
| Pipeline, real 3-stage | 5.36 s → 3.20 s (**1.67×**) | `results/ablations.json` |
| 100-task correctness | 100/100 in every mode | `results/engine_*.json` |
| Real-model RL | **regressed** 10/30 → 4/30 | `results/real_training.json` |
| Tiny-model RL | held-out token acc 33.3% → 58.3%, exact 0 → 50% | `results/tiny_rl.json` |

Negative results are kept: caching **loses** on cheap tasks (0.91–0.95×), prefix-affinity scheduling showed **no gain**, sustained KV memory sharing was **not** achieved with the HF cache, and the real-model GRPO run did not improve.

## Quickstart

Requirements: Python ≥ 3.10, `numpy`; optional `torch` + `transformers` for model tests; `pytest` for tests. The model tests use the locally cached `Qwen/Qwen2.5-0.5B-Instruct` and skip if unavailable.

```bash
python -m pip install -e ".[dev]"
python -m pytest tests -q                       # 55 tests
python scripts/sweep_tasks.py                   # 100 tasks: reference vs optimized
python scripts/run_engine_bench.py              # cold + warm engine benchmark (~35 min)
python scripts/run_interleaved.py 40            # fair per-task mode comparison (~21 min)
python scripts/run_ablations.py                 # env/model/training/schedule measurements
python -m cheaprl.training.demo_rl              # tiny-model GRPO learning
python -m cheaprl.benchmarks.real_training 8 30 2   # real Qwen agent eval + 2 LoRA steps (~7 min)
```

Everything runs locally. No paid API, no rented GPU, no network inference.

## Correctness guarantees (tested)

* A forked KV branch is independent; the parent’s tensors are never mutated.
* A child token prefix always extends its parent’s exact prefix.
* Artifact reads verify SHA-256; corruption is a miss, never a wrong answer.
* Mutating, external, and nondeterministic operations are never cached.
* A cache key without complete dependency coverage (or an unaudited path-independence claim) is a miss.
* Packed training is the same objective as independent training (fp64 proof), including the first response token and PPO clipping.
* Logged logprobs are checked against recomputation; mismatches disable reuse.
* Stale policy versions are rejected by the trainer.
* Unsafe snapshot paths are rejected.

## Documented limitations

* CPU-only; all absolute timings are for this i5-1155G7 and do not transfer to CUDA.
* The filesystem backend is slow on Windows (clone ~143 ms for 40 files).
* KV memory sharing is transient after the first append (HF `DynamicCache` concatenates).
* The real-model RL recipe failed; the tiny-model demo is the learning evidence.
* Docker/CRIU/Firecracker/os4agent and ForkRL are unavailable here; they are BLOCKED, not mocked.
* No multi-host or production claims.

## Reports

All required reports are in [`reports/`](reports/):

`UPSTREAM_REVERSE_ENGINEERING.md`, `COMPUTATIONAL_WASTE_INVENTORY.md`, `ARCHITECTURE.md`, `CORRECTNESS_VALIDATION.md`, `GRADIENT_EQUIVALENCE.md`, `LOCAL_BENCHMARK_RESULTS.md`, `ABLATION_RESULTS.md`, `FAILURE_ANALYSIS.md`, `PERFORMANCE_CEILING.md`, `REMAINING_BOTTLENECKS.md`, `GPU_QUALIFICATION_PLAN.md`, `FINAL_ENGINEERING_VERDICT.md`.

Overall readiness: **5/10** — strong correctness foundation, bounded measured gains, no GPU evidence, failed real-model RL recipe, upstream comparison blocked. See the final verdict for component-by-component GO / CONDITIONAL GO / NO GO / BLOCKED labels.

## Upstream provenance

* ForkRL `f1a682576d142c231c0c0feb62bbda9a9834d6d6` (MIT).
* os4agent `c3d7c8523a3a80a942de9b8a9c2443be02bb6a48`.
* Paper: *BunshinRL: Whole-Workspace Forking for Agentic Reinforcement Learning Rollouts*, arXiv 2611.10453.

The upstream checkout is kept unmodified outside this repository.

## License

MIT. See `LICENSE`.
