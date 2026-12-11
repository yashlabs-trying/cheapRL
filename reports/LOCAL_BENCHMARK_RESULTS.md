# Local Benchmark Results

Machine: Intel Core i5-1155G7 (4C/8T), 16 GB RAM, Windows 11, Python 3.13, torch 2.14 CPU, transformers 5.17. No GPU, no Docker, no paid services.

Raw data: `results/engine_summary.json`, `results/engine_cold.json`, `results/engine_cold.json`, `results/engine_warm.json`, `results/interleaved.json`, `results/component_ablation.json`, `results/task_sweep.json`, `results/ablations.json`, `results/model_memory.json`, `results/tiny_rl.json`, `results/real_training.json`.

## 1. The 100-task suite

25 families × 4 workloads = 100 tasks. 20 per category, 50 development (params 1–2) and 50 held-out (params 4–6):

| Category | Families | Tasks | Focus |
|---|---:|---:|---|
| A code optimization | 5 | 20 | loops, dedupe, fibonacci, string building, pair counting |
| B systems performance | 5 | 20 | queue front removal, lock contention, JSON re-parse, copy depth, chunked writes |
| C inference engineering | 5 | 20 | matmul, tokenizer, KV-cache copying, batching overhead, softmax |
| D debugging/correctness | 5 | 20 | race, stale cache, state contamination, truncation, version compare |
| E branching/exploration | 5 | 20 | config search, variant selection, fallback, two-sum, hill climb |

Each task has a reference implementation, an optimized or fixed implementation, executable assertions, and a timing harness. Debugging tasks’ reference implementations intentionally fail.

Task-level gate (`scripts/sweep_tasks.py`):

* 100/100 optimized implementations pass;
* all normal reference implementations pass;
* all debugging reference implementations fail as designed;
* `bad_count: 0`;
* aggregate benchmark time: **2.489 s (reference) vs 0.135 s (optimized)**, an 18.4× algorithmic improvement. This is a property of the reference solutions, not of our engine.

## 2. Engine benchmark design

Every task’s trajectory has 8 branches:

`baseline`, `candidate`, 4 identical `duplicate`s, one `cosmetic` (comment-only change), one `broken` (syntax error).

Every branch first verifies the **shared starting state**, then applies its candidate and verifies it. Comparisons:

| Mode | Workspace | Build/test reuse |
|---|---|---|
| `independent` | fresh temp dir per branch | none |
| `env` | snapshot + clone | none |
| `tests` | fresh dir per branch | build + test cache |
| `cache` | snapshot + clone | build + test cache |
| `full` | snapshot + clone | build + test cache + trajectory tree |

All modes run the same 8 branches and the same correctness expectations. Every mode was **100/100 correct**.

## 3. Full-suite totals (order-confounded, shown for raw scale)

| Mode | Tasks | Correct | Subprocesses | Wall | Cold hit rate | Avoided run-time |
|---|---:|---:|---:|---:|---:|---:|
| independent | 100 | 100 | 1600 | 734.8 s | — | — |
| env | 100 | 100 | 1600 | 449.4 s | — | — |
| tests | 100 | 100 | 900 | 387.7 s | 62.5% | 364.9 s |
| cache (cold) | 100 | 100 | 900 | 635.0 s | 62.5% | 622.8 s |
| full (cold) | 100 | 100 | 900 | 466.6 s | 62.5% | 426.9 s |
| cache (warm) | 100 | 100 | 200 | 86.2 s | 95.8% | 919.2 s |
| full (warm) | 100 | 100 | 200 | 104.6 s | 95.8% | 630.0 s |

**Caveat:** modes ran sequentially, so later modes benefited from OS caching and earlier modes paid cold-start costs. For example, `cache` (second) looks slower than `full` (third). These totals are not used for the speedup claims below.

## 4. Fair interleaved comparison (`results/interleaved.json`)

40 tasks stratified across categories (8 each); every task runs every mode back-to-back, with the mode order rotated per task.

| Mode | Wall sum | Mean/task | Subprocesses | Correct |
|---|---:|---:|---:|---:|
| independent | 283.26 s | 7.081 s | 640 | 40/40 |
| env | 273.10 s | 6.827 s | 640 | 40/40 |
| tests | 233.09 s | 5.827 s | 360 | 40/40 |
| cache | 230.86 s | 5.772 s | 360 | 40/40 |
| full | 230.88 s | 5.772 s | 360 | 40/40 |

Per-task speedup vs independent:

| Mode | Mean | Median | Wins | Losses | p10 | p90 |
|---|---:|---:|---:|---:|---:|---:|
| env | 1.048× | 1.003× | 21 | 19 | 0.821× | 1.168× |
| tests | 1.144× | 1.044× | 25 | 15 | 0.833× | 1.535× |
| cache | 1.156× | 1.048× | 23 | 17 | 0.849× | 1.290× |
| full | 1.145× | 1.070× | 24 | 16 | 0.874× | 1.407× |

**Crossover:** sorting tasks by independent wall time and splitting into thirds:

| Third | env | tests | cache | full |
|---|---:|---:|---:|---:|
| cheapest | 0.942× | 0.944× | 0.907× | 0.946× |
| most expensive | 1.164× | 1.476× | 1.487× | 1.461× |

Interpretation: reuse is a **loss** on cheap tasks (hashing, snapshots, clone, DB bookkeeping cost more than the avoided subprocess) and a **1.46–1.49× win** on the expensive third. This is the honest crossover; there is no universal speedup.

Per-category mean speedup for `full` vs `independent` on the interleaved set: A 1.29×, C 1.26×, B 1.08×, D 1.09×, E 1.01×.

Branch-creation latency (all interleaved runs): independent p50 5.32 ms / p95 7.84 ms; full p50 9.51 ms / p95 13.16 ms (the extra is snapshot/clone/hash/tree bookkeeping).

## 5. Model inference (`results/ablations.json`)

Qwen2.5-0.5B-Instruct (24 layers, 896 hidden, 14 heads, 2 KV heads, 32k context), fp32 CPU. 14-turn scripted tool dialogue, 2 decode tokens/turn.

| Strategy | Computed prefill tokens | Reused tokens | Prefill time | Peak retained KV | Total context |
|---|---:|---:|---:|---:|---:|
| A sliding | 2382 | 0 | 32.1 s | 0 | 2382 |
| B append-only | **567 (-76.2%)** | 3911 | **10.9 s (2.95×)** | 13.9 MB | 4478 |
| C checkpointed | 860 (-63.9%) | 2220 | 15.8 s | 9.0 MB | 3080 |

* Batched decode of 8 branches sharing a prefix: 1.642 s → 0.452 s (**3.63×**), max logit diff `2.07e-5`.
* Model load RSS 1.28 GB; +KV 0.61 GB for a 226-token prompt; reported KV bytes 5.3 MB; 8 forks after one decode step 44.6 MB (copy-on-append).
* Real packed forward vs independent on 8 branches: max logit diff `8.58e-5` (fp32).

## 6. Training

### 6.1 Gradient equivalence

See `GRADIENT_EQUIVALENCE.md`: 2–32 branches, max gradient error `2.1e-14` (fp64), loss difference 0.

### 6.2 Packed backward time

Tiny 3-layer model, 8 branches, prefix 24, suffix 8, 10 repetitions:

* independent backward: 158.3 ms/iteration;
* packed backward: 31.5 ms/iteration;
* **5.03×** faster; supervised-token reduction 58.3%.

### 6.3 End-to-end RL (synthetic, learnable task)

`cheaprl.training.demo_rl`, 200 steps, 16 samples/group, 2-token responses, 8-token vocab:

| Metric | Before | After |
|---|---:|---:|
| held-out token accuracy | 33.3% | **58.3%** |
| held-out exact match | 0/12 | **6/12 (50%)** |
| train exact match | — | 55% |

Reward: first 20 steps 0.253 → last 20 steps 0.622. **136/200 steps were skipped** because the group had zero reward variance. Learning works, but sample efficiency is poor on sparse rewards.

### 6.4 Real-model agent and GRPO qualification

30 held-out multiple-choice optimization tasks; Qwen2.5-0.5B chooses among A–D (one verified-correct-and-faster option, positions randomized). 8 development tasks, 4 rollouts each, LoRA r=4 on q/v, 2 GRPO steps, lr 1e-3.

| Metric | Result |
|---|---|
| held-out success before | 10/30 (33.3%) |
| held-out success after | 4/30 (13.3%) |
| greedy choice distribution before | A×30 |
| greedy choice distribution after | D×30 |
| rollout mean reward | 0.156 |
| groups with reward variance per step | 1 of 8 |
| logged vs recomputed logprob error | 7.8e-8 |
| training time | 2 × ~10 s (total run 405 s) |
| loss step 0 / step 1 | -1.9e-6 / -0.0577 |

**No policy improvement.** Two steps at lr 1e-3 on 32 short trajectories collapsed the greedy choice from A to D and reduced held-out success. This is reported as a failed qualification, not hidden. The tiny-model run is the evidence that the learning path is functional when the reward has signal; the real-model result says the data/step budget and learning rate were inadequate.

## 7. Pipeline

32 real items (subprocess rollout, CPU verify, CPU reduction): synchronous 5.36 s → pipelined 3.20 s (**1.67×**). 48 synthetic items with 8 ms/4 ms/8 ms stages: 1.00 s → 0.42 s (2.39×). The synthetic number is labelled as such; the real number includes subprocess startup.

## 8. Tier coverage (as actually run)

| Tier | Coverage |
|---|---|
| Tier 1 synthetic primitives | thousands of fork/lookup/cache operations in tests; 2.85 µs memory fork |
| Tier 2 real engineering tasks | **100/100 tasks**, all modes |
| Tier 3 real local model agent | **30/30 held-out tasks** executed with Qwen2.5-0.5B |
| Tier 4 local training | tiny-model RL (learning shown) + real LoRA GRPO (2 steps, no improvement) |

No mock was substituted for real model computation. Where hardware prevented a measurement (GPU, ForkRL, Docker), the result is marked BLOCKED.
