# Architecture

## 1. One-sentence design

Represent every rollout as a branch of an immutable, content-addressed trajectory tree; attach reusable artifacts (KV prefixes, environment snapshots, tool/build/test results) to nodes with explicit validity contracts; train on a packed tree whose attention mask and loss reproduce independent training exactly.

## 2. Module map

```
cheaprl/
├── artifacts/
│   ├── store.py     content-addressed blobs, SQLite refcounts, integrity, LRU budget
│   ├── keys.py      dependency fingerprints, op classes, coverage, sound cache keys
│   └── cache.py     tool/build/test/experiment reuse + statistics
├── trajectory/
│   └── tree.py      immutable nodes, fork/append/snapshot/restore/resolve/invalidate/release
├── inference/
│   ├── model.py     local transformers wrapper, token accounting via embedding hook
│   ├── kv.py        KVCache fork, reference-counted PrefixCache, budget eviction
│   ├── prompts.py   sliding / append-only / checkpointed-compaction strategies
│   └── batching.py   real batched decode (prefix-affinity scheduler removed; see reports/repair/SCHEDULER_QUALIFICATION.md)
├── training/
│   ├── tiny_model.py float64 test transformer with explicit masks/positions
│   ├── tree_pack.py  packed shared-prefix batches + GRPO objective + equivalence proof
│   ├── grpo.py       reference GRPO, logged-logprob verification, policy validation
│   ├── lora.py       dependency-free LoRA injection
│   └── demo_rl.py    end-to-end learning qualification
├── environments/
│   └── base.py      MemoryEnv (COW), FsEnv (isolated snapshots), ContainerEnv (detect), probes
├── scheduling/
│   └── pipeline.py  bounded queues, backpressure, cancellation, policy versions
├── benchmarks/
│   ├── tasks.py     25 families × 4 workloads = 100 real tasks
│   ├── runner.py    isolated task execution + independent/env/tests/cache/full modes
│   └── real_training.py 30-task real-model agent + LoRA GRPO qualification
└── tests/           55 tests, incl. model-backed correctness tests
```

## 3. Core data model

### Node

A node is frozen and stores:

* identity: content-derived id, parent id, monotonic sequence, task id;
* model identity `(name, revision, adapter)` and policy version;
* exact token prefix (`tuple[int]`) and environment snapshot digest;
* tool history, filesystem fingerprint, dependency fingerprint, RNG state;
* local artifacts `(name, digest, size)`, reward, validity, reason, metadata.

### Invariants (checked by `TrajectoryTree.verify`)

1. Every parent exists; no cycles.
2. A child’s token prefix starts with the parent’s full prefix.
3. The node id is re-derivable from its content.
4. Artifact references resolve on the ancestor path, and (with `strict_refcount`) the store’s refcount equals the number of local owners.
5. Invalidated nodes are excluded from prefix search but retained until release.

### Operations

| Operation | Semantics |
|---|---|
| `create_root` | new root with task/model/policy and optional artifacts |
| `fork` | sibling branch with identical tokens/state, no mutation of the parent |
| `append_transition` | child with extended token prefix + new artifacts/tool/env state |
| `snapshot` | store an environment payload; the `Snapshot` owns a refcount |
| `restore` | new branch from the snapshot state (sibling, same tokens) |
| `resolve_artifact` | walk ancestors, verify the blob’s SHA-256, return bytes |
| `invalidate` | mark a subtree stale (policy/model/time/task predicate) |
| `release` | release a subtree; unref artifacts owned by released nodes |
| `verify` | structural, token-prefix, id, artifact and cycle checks |

### Memory/reference ownership

Nodes own only the artifacts they added locally; ancestors’ artifacts resolve by path. Releasing a subtree dereferences only that subtree’s local artifacts. Snapshots hold their own reference until `release_snapshot`. The store enforces a byte budget: it evicts **unreferenced** blobs LRU-first and raises rather than dropping live data.

## 4. Cross-layer reuse contracts

A cache key is a canonical JSON hash of: operation + version, argv, **effective cwd**, stdin, selected env vars, declared files or full-tree hash, tool versions, policy, seed.

Operation classes:

| Class | Reusable? |
|---|---|
| `PURE` | yes, with `FULL_TREE` or audited `DECLARED` coverage |
| `READ_ONLY` | same |
| `MUTATING` | never |
| `EXTERNAL` | never |
| `NONDETERMINISTIC` | never |

Coverage rules encode the soundness argument: uncertain coverage is a miss. Full-tree coverage hashes every visible entry (path, kind, exec bit, size, content; symlinks by target). Declared coverage requires `audited=True`.

**Path independence** is explicit. Because two branches live in different absolute directories but can have identical content, the benchmark uses `normalize_cwd=True` only with `audited_path_independence=True`. Without the audit, the key includes the absolute path. A command that prints `cwd` is not sound to normalize; this is documented and tested.

Every artifact read for reuse is hash-verified. A corrupted blob becomes a cache miss, never a wrong answer.

## 5. Inference reuse

`KVCache` stores immutable per-layer `(key, value)` tensors. `fork()` shares those tensors. HuggingFace’s append path concatenates into a new tensor, so the parent is never mutated; the prefix is copied into the child on its first append. This is measured and reported (5.3 MB per 226-token prefix; 8 forks after one token = 44.6 MB). Prefill compute is genuinely avoided; sustained KV sharing after decode is not claimed without a custom attention backend.

`PrefixCache` keys on `(model name, revision, exact token tuple)`, reference-counts entries, and evicts by token budget. The model wrapper counts tokens at the embedding layer, not from a self-reported counter.

Prompt strategies:

* **A sliding**: rebuild system + task + last-k steps; no cache.
* **B append**: stable chat-template prefix; token-diff; extend KV; fallback to rebuild if the prefix is not stable.
* **C checkpointed**: compacted history at intervals; rebuild at compaction, reuse between.

## 6. Training reuse

The packed sequence is `[prefix | response_1 | ... | response_N]` with a block-structured additive mask: prefix causal to itself, branch *i* to prefix + itself, and never to branch *j*. Positions restart at `len(prefix)`.

The first response token is predicted by the **last prefix position**, which is shared. The implementation computes that boundary term once from the shared logits and sums per-branch losses, exactly matching N independent forwards. This detail is essential; dropping it silently changes the objective.

Loss = weighted sum of per-branch mean NLL over supervised response tokens (observations can be masked). GRPO uses the same token set, PPO clipping, and token-count normalization as the reference path.

## 7. Environments

* `MemoryEnv`: deterministic key/value state; children overlay the parent; forking freezes the parent (a forked ancestor is immutable); fork is 2.85 µs.
* `FsEnv`: isolated directory; snapshot/restore tar; clone copy or hardlink; `run()` refuses hardlinked workspaces unless explicitly allowed; output/time limits; allowlisted env.
* `ContainerEnv`: Docker detection and minimal create/commit; unavailable here.
* Probes: Firecracker, CRIU, os4agent are reported unavailable with reasons. No custom kernel is required.

## 8. Scheduling

`Pipeline` provides bounded stage queues, backpressure, per-stage metrics, cancellation, deterministic single-worker mode, and policy-version rejection. Rollout → verify → train overlap without allowing a stale policy into an update. Cross-epoch asynchronous RL is deliberately not enabled.

## 9. Determinism and reproducibility

* Node ids are content-derived (including a tree nonce and sequence).
* RNG state is stored per node; replay is structural, not time-dependent.
* `to_dict`/`from_dict` round-trips the tree.
* `MemoryEnv` digests are canonical JSON.
* Task checks and timings run in subprocesses with content-addressed inputs.
* All benchmark commands and raw JSON are in `results/` and `scripts/`.

## 10. What is deliberately absent

No graph database, no Kubernetes, no dashboard, no auth/billing, no distributed production claim. No fake GPU metrics. No reuse of `MUTATING` or nondeterministic operations. No claim that CPU speedups transfer to CUDA.
