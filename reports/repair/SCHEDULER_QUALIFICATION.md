# Scheduler Qualification (Problem 5)

Script: `scripts/repair/scheduler_qual.py`. Raw data: `results/repair/scheduler_qual.json`.

## 1. Reproducing the no-gain result (frozen simulator)

| workload | capacity | FCFS makespan / hit tokens / evictions | affinity makespan / hit tokens / evictions |
|---|---|---|---|
| original (48 req, shared 120-token prefix) | 5000 | 2.007 / 5681 / 0 | 2.007 / 5681 / 0 |
| original | 400 | 2.007 / 5681 / 0 | 2.007 / 5681 / 0 |
| original | 200 | 2.007 / 5681 / 0 | 2.007 / 5681 / 0 |
| 4 interleaved families × 8 | 200 | 3.171 / 1050 / 24 | 3.171 / 1050 / 24 |
| 4 interleaved families × 8 | 700 | 1.596 / 4200 / 0 | 1.596 / 4200 / 0 |

The two policies are identical everywhere, **including under eviction pressure**. This follows from the code itself:

* "Affinity" only re-sorts *within* a batch that has already been dequeued in FCFS order. Every request in the batch is then admitted, so the set of requests and their cache interactions are the same.
* The simulator is not connected to any execution path. No real request was ever scheduled by it, so it could not change backend behavior.
* Its accounting is inconsistent: admissions add only unshared tokens, while evictions subtract whole request lengths. This undercounts evictions (0 at capacity 200 in the original workload).

## 2. Where ordering does matter (real model)

Qwen2.5-0.5B on CPU. Three prompt families (132–144 tokens) × 4 requests each, arriving interleaved (A1 B1 C1 A2 …). The real `PrefixCache` has a budget of 152 tokens (about one prefix), and every request prefills its family prefix and then extends it. Two repetitions:

| policy | wall s (rep 1 / rep 2) | prefill tokens | hits / misses | evictions | p50 completion s |
|---|---|---|---|---|---|
| FCFS | 39.8 / 42.7 | 1716 | 0 / 12 | 11 | 23.9 / 23.5 |
| **group batching** (known shared prefix) | **17.1 / 12.8** | **474** | 9 / 3 | 2 | 10.7 / 7.4 |
| bounded affinity (window 4) | 20.5 / 26.5 | 756 | 7 / 5 | 4 | 11.4 / 19.0 |

Ordering matters when the cache is capacity-limited and requests sharing a prefix are interleaved. Simple group batching beats the custom affinity heuristic (2.3–3.3× vs FCFS here). Bounded affinity only approximates grouping, because the window cannot see beyond 4 requests.

## 3. Is a scheduler needed in cheapRL?

* **Model requests:** cheapRL's rollouts are already grouped by construction. `agent_rl.sample_group` prefills a prompt once and decodes all G samples from it (now over a persistent shared-prefix cache), which is exactly the winning "group batching" policy, with no queue.
* **Environment, verification, training:** the existing bounded pipeline (`scheduling/pipeline.py`, FCFS worker queues with policy-version rejection) remains. No affinity is involved.
* **Backend-native scheduling** (vLLM / SGLang continuous batching) handles cross-request prefix reuse on GPU. Duplicating it in cheapRL is not justified.

## 4. Gate and verdict

| Criterion | Result |
|---|---|
| Repeatable end-to-end benefit of affinity over FCFS/batching | **No.** The simulator is identical to FCFS, and on the real model affinity is worse than grouping. |
| Changes real execution | No (never wired to execution) |
| Complexity | about 100 lines plus a test asserting a non-effect |

**Verdict: REMOVED.** `simulate`, `PrefixTrie`, `Request` and `SimResult` are deleted from `cheaprl/inference`. The real batched-decode functions moved to `cheaprl/inference/batching.py`. The frozen simulator is preserved verbatim, for evidence only, in `scripts/repair/legacy_affinity_sim.py`. The test `test_simulator_affinity_beats_fcfs_on_shared_prefix` was removed: it asserted `>=`, which an identical result satisfies. The retained scheduling mechanism is group rollouts plus the FCFS bounded pipeline.
