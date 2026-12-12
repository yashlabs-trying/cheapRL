# Correctness Validation

## 1. Test inventory

Command: `python -m pytest tests -q` (exit code 0).

| File | Tests | Area |
|---|---:|---|
| `tests/test_artifacts_tree.py` | 14 | store integrity/refcounts/budget, fingerprints, tool/build/test cache, tree sharing/release/snapshot/invalidation/determinism/concurrency |
| `tests/test_environments.py` | 8 | memory COW isolation/freeze/latency, FS snapshot/restore/isolation/alias guard, backend honesty |
| `tests/test_kv.py` | 6 | extend-vs-full logits, fork isolation, prefix-cache hit without forward, embedding-hook accounting, storage sharing, eviction |
| `tests/test_prompts_scheduler.py` | 3 | append-vs-sliding prefill reduction, compaction, batched-vs-individual decode (affinity simulator test removed with the scheduler) |
| `tests/test_training.py` | 9 | GRPO advantages, gradient equivalence 2/4/8/16 + multiple seeds, packed GRPO incl. clipping, logged logprobs + drift, recompute accounting |
| `tests/test_adversarial.py` | 7 | corrupted tool/test results, crash-partial blobs, experiment source separation, stale policy rejection, unsafe tar paths, nondeterminism refusal |
| `tests/test_pipeline.py` | 6 | all-items delivery, bounded queue, stale rejection, cancellation, async speedup, deterministic mode |
| `tests/test_real_model_pack.py` | 1 | real Qwen2.5-0.5B packed-vs-independent logits |
| **Total** | **55** | |

Reproduce:

```bash
python -m pytest tests -q
```

Slow/model tests use the locally cached `Qwen/Qwen2.5-0.5B-Instruct`; they skip if the model is unavailable.

## 2. Key correctness results

### 2.1 KV cache

* Extending a fork with one token matches a full recompute: `max |Δlogits| < 2e-4` (fp32; test tolerance `2e-4`).
* Two forks from one parent produce different, independently correct logits; the parent’s tensors are unchanged.
* A prefix-cache hit performs **zero** additional model forward calls (`stats.calls` unchanged).
* Tokens counted by the embedding hook equal tokens actually fed: exact equality.
* At fork time, child layers reference the same tensor storage as the parent (unique bytes do not double).

### 2.2 Trajectory tree

* 5-node fork/append tree: token prefixes, artifact resolution, shared-token accounting and refcounts verify.
* Releasing one branch leaves the sibling readable; releasing the root releases the remaining subtree; all artifact refcounts return to 0.
* Snapshot/restore creates a sibling with identical state; invalidation propagates to the subtree but not to the restored sibling.
* Deterministic ids survive `to_dict`/`from_dict`; strict refcount verification passes.
* 16 concurrent forks from one node produce unique nodes and a consistent tree.

### 2.3 Environments

* Child writes never appear in the parent; a forked parent is frozen.
* FS snapshot/restore reproduces the exact content hash.
* Hardlinked branches are refused before running a command (`IsolationError`); API writes break the link safely.
* Unsafe `../` tar members are rejected.
* Every backend is reported with an explicit availability reason.

### 2.4 Cache soundness

* Changing any file invalidates a full-tree key; changing a selected env var invalidates; a missing declared dependency hashes as `MISSING`.
* Mutating and nondeterministic operations are executed but never reused (`refused` counter increments).
* Corrupting a tool/test output blob causes a **miss and re-execution**, not a wrong result (`integrity_rejections` increments).
* Crash-partial temp blobs are invisible to readers.
* Measured and simulated experiment records cannot overwrite each other.

### 2.5 Training

* Packed loss equals the independent loss and gradients down to fp64 noise (see `GRADIENT_EQUIVALENCE.md`).
* Packed GRPO matches the independent GRPO loss and gradients including when clipping is active.
* Logged logprobs match recomputation to `7.8e-8` (real Qwen) and `1e-9` (tiny model); a perturbed model is detected.
* Mixed policy versions are rejected.
* An end-to-end tiny-model GRPO run improves held-out token accuracy 33.3% → 58.3% and exact match 0 → 50%.

## 3. Benchmark correctness

The 100-task suite was executed in all modes; every mode reported **100/100 correct**:

```
independent: 100/100, 1600 subprocesses
env:         100/100, 1600 subprocesses
tests:       100/100,  900 subprocesses
cache:       100/100,  900 subprocesses (cold), 200 (warm)
full:        100/100,  900 subprocesses (cold), 200 (warm)
```

The task-level gate (`scripts/sweep_tasks.py`) asserts:

* every optimized implementation passes its checks;
* normal tasks’ slow implementation passes;
* debugging tasks’ buggy implementation **fails** (as designed);
* result: `bad_count: 0`.

## 4. Known numerical tolerances and their justification

| Check | Tolerance | Why |
|---|---|---|
| KV vs full logits (fp32 Qwen, CPU) | `2e-4` abs | different matmul reduction order / threading, not a logic difference |
| Real packed forward equivalence | `2e-4` abs | observed `8.58e-5`; fp32 |
| Tiny-model gradient equivalence | `1e-9` abs | observed `2.1e-14` in fp64 |
| Logged logprobs (real) | `1e-5` | observed `7.8e-8` |
| Logged logprobs (tiny) | `1e-9` | observed `~1e-10` |

No optimization is enabled by silently widening a tolerance; the tolerances are stated per test and tied to the observed error.

## 5. What is not validated

* Multi-GPU / CUDA kernels, NCCL reductions, and vLLM prefix caching.
* Distributed multi-host execution (only local threads/processes).
* Docker/Firecracker/CRIU/os4agent backends (unavailable on this host).
* Official ForkRL numbers (BLOCKED: unsupported OS).
* Long-horizon RL improvement on real agent tasks (we ran 2 updates; see failure analysis).
