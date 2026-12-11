# Computational Waste Inventory

Legend for **Status**: `VERIFIED` = we read the code and/or measured the effect; `PLAUSIBLE` = the mechanism exists but its impact was not isolated; `ABSENT` = checked and not found in the relevant path; `BLOCKED` = cannot test on this host.

The measured numbers referenced here come from `results/ablations.json`, `results/interleaved.json`, `results/engine_summary.json`, and `results/gradient_equivalence.json`.

## 1. Model inference

| # | Potential waste | Status | Cause | Eliminable? | Semantics preserved? | Expected benefit | Memory trade-off | Complexity | Fails when |
|---|---|---|---|---|---|---|---|---|---|
| M1 | Repeated system/task prefill | VERIFIED | Upstream rebuilds the prompt each step (`envs/osworld/agent.py:245-259`); vLLM may prefix-cache internally but the client does not manage or measure it | Yes, with exact token-prefix KV reuse | Yes if token prefix and model revision are identical | **76.2% fewer computed prefill tokens** over a 14-turn dialogue (2382 → 567); prefill time 32.1 s → 10.9 s (2.95×) | Retained KV grows (13.9 MB at 366-token context) | Medium | Chat template is not prefix-stable; model/revision changes; context compaction changes the prefix |
| M2 | Duplicated prefill across branches | VERIFIED | Independent rollouts each prefill the same prefix | Yes: fork the KV cache | Yes (verified logits match full recompute) | 8-branch batched decode 1.64 s → 0.45 s (3.63×) at batch level; prefill computed once | Prefix tensors shared at fork; first append copies the prefix per branch | Medium | Branches diverge immediately and never share a prefix; cache budget too small |
| M3 | KV cache memory blow-up | VERIFIED (trade-off) | HF DynamicCache concatenates on append; each branch re-materializes the prefix | Partially (chunked/COW caches at kernel level) | Yes if implemented at the attention backend | Prevents N× prefix memory; our Python path does not achieve it after append | 5.3 MB per 226-token prefix; 8 forks after one token = 44.6 MB | High (needs attention-kernel work) | No custom kernel / backend support |
| M4 | Sliding-window prompt growth vs compaction | VERIFIED | Retaining all history grows context; compaction rebuilds | Choose per workload | Compaction changes the model input (not equivalent) | Append-only uses 76% fewer prefill tokens but 88% more total context (4478 vs 2382 tokens); compact uses 64% fewer prefill tokens with 3080 context and 2 rebuilds | Append retains 13.9 MB; compact 9.0 MB | Low | Compaction threshold too low (constant rebuilds) or too high (decode cost) |
| M5 | Repeated tokenization/serialization | PLAUSIBLE | Each turn re-tokenizes the whole prompt | Yes with token-diff of a prefix-stable template | Yes if diff is exact | Not isolated; included in step time | None | Low | Template not prefix-stable |
| M6 | Fragmented/preempted prefix cache | ABSENT (not implemented upstream) | vLLM internal, unobserved | Backend-specific | — | Unknown | — | High | — |

## 2. Training

| # | Potential waste | Status | Cause | Eliminable? | Semantics preserved? | Expected benefit | Memory trade-off | Complexity | Fails when |
|---|---|---|---|---|---|---|---|---|---|
| T1 | Per-step sample expansion duplicating prefixes | VERIFIED | `core/train_grpo.py:49-57` emits one sample per step, each re-encoding the full conversation | Yes: trajectory-tree samples | Yes if masks/advantages/normalization are preserved | O(S²) → O(S) prefix tokens for an S-step rollout | Negligible | Medium | Loss normalization differs; observations must stay masked |
| T2 | One forward per sample (no packing) | VERIFIED | `core/train_grpo.py:134-140` | Yes: padded batch or tree-packed sequence | Yes for padded batches; tree packing needs proof | Fewer kernel launches / better utilization; not separately isolated here | Padding adds memory | Medium | Sequences too heterogeneous and padding dominates |
| T3 | Shared-prefix forward/backward recomputation | VERIFIED (in our reference comparison) | Independent branches recompute prefix | Yes: tree-packed attention | **Yes in fp64: max grad diff 2.1e-14**, loss diff 0, logits 3.3e-16 | 58.3% fewer tokens at 8 branches; **5.03× faster backward** in our tiny-model measurement | Packed attention mask is O(T²); for 16 branches mask grows quadratically | Medium | Branch prefixes differ; positions not reset; first-response-token boundary handled incorrectly |
| T4 | Old-policy recomputation | VERIFIED | `core/train_grpo.py:148-150` recomputes after rollout | Yes: log logprobs at generation | Yes if the exact sampling distribution is recorded | Removes one full forward over every supervised token | Small storage | Low–Medium | Temperature/top-p/processors/stop tokens are not reproduced exactly; model/revision mismatch; numerical drift |
| T5 | Poor batch utilization / padding | VERIFIED (unbatched) | Single-sample forwards | Yes | Yes | Not isolated; kernel-level batching left to GPU phase | Padding memory | Low | Tiny sequences; launch overhead dominates |
| T6 | Repeated data encoding | VERIFIED | `:112-131` re-encodes each sample | Yes | Yes | Included in T1 | — | Medium | Vision inputs make encoding non-prefix-stable |
| T7 | Model reload between epochs | VERIFIED | `core/loop.py:142-155` restarts vLLM | Partially (hot reload) | Yes | Not measured locally | — | Low | Adapter/API incompatibility |
| T8 | Host↔device transfers | PLAUSIBLE | Separate rollout/train hosts, rsync of traces | Partially | Yes | Not isolated | — | Low | Large traces |

## 3. Environment

| # | Potential waste | Status | Cause | Eliminable? | Semantics preserved? | Expected benefit | Memory trade-off | Complexity | Fails when |
|---|---|---|---|---|---|---|---|---|---|
| E1 | Repeated workspace creation | VERIFIED | Every rollout boots/sets up an environment | Yes: snapshot + clone | Yes if clone is isolated | 40-task interleaved: env reuse alone 1.048× mean (1.164× on expensive third, 0.942× on cheap third) | Snapshot storage | Medium | Workspace writes shared inodes in place; snapshots stale |
| E2 | Repeated process/service init | VERIFIED | Containers start per group; kernel fork avoids per-rollout boot upstream | Backend-specific | Yes | Not isolated on Windows | High for containers | High | No kernel/container support |
| E3 | Expensive snapshots/restores | VERIFIED | Our FS snapshot 33 ms / restore 144 ms for 40 files on Windows | Tune format/backend | Yes | Clone time 143 ms; only pays on expensive tasks | Disk | Medium | Tiny workspaces (overhead dominates) |
| E4 | Memory duplication across branches | VERIFIED | Copies by default | Yes: CoW/overlay | Yes if no in-place aliasing | In-memory env: 2.85 µs/fork, shared until write | Needs immutable ancestors | Medium | Untrusted process mutates shared pages |
| E5 | Sequential cloning | PLAUSIBLE | Upstream serializes some clones (`core/systems.py:243-247`) | Yes | Yes | Not measured | — | Medium | CRIU cannot handle concurrency |
| E6 | Redundant tool execution | VERIFIED | Repeated identical actions | Yes: tool-result cache | Only for pure/read-only ops with full deps | Included in E1/test cache; 62.5% cold / 95.8% warm hit rate | Artifact storage | Medium | Command is nondeterministic or mutating; dependency coverage incomplete |

## 4. Engineering workloads

| # | Potential waste | Status | Cause | Eliminable? | Semantics preserved? | Expected benefit | Conditions |
|---|---|---|---|---|---|---|---|
| W1 | Repeated compilation | VERIFIED | Every branch compiles unchanged files | Yes: content-addressed build cache | Yes when inputs+toolchain are in the key | Build cache hit on duplicate branches; cold suite still pays first compile | Compiler version/flags/env must be complete |
| W2 | Repeated tests over unchanged files | VERIFIED | Same verification re-run per branch | Yes: dependency-aware test cache | Yes only with sound dependency coverage | **95.8% warm hit rate**, 100 tasks; 1.49× mean on expensive third | Any unhashed input invalidates soundness |
| W3 | Repeated analysis of identical artifacts | VERIFIED | Re-parsing same repo/files | Yes: content-addressed artifacts | Yes if parser version is in the key | Not isolated | — |
| W4 | Duplicate experiment measurement | VERIFIED | Same hardware/config experiment re-run | Deduplicate by fingerprint | Yes, but measurements are noisy | `experiment_cache` records source (`measured` vs `simulated`) and dedupes | Uncertainty must be stored; not a speed claim |

## 5. Scheduling

| # | Waste | Status | Cause | Eliminable? | Measured effect |
|---|---|---|---|---|---|
| S1 | Pipeline stalls | VERIFIED | Synchronous epoch loop upstream | Yes, with bounded async stages | Real workload 5.36 s → 3.20 s (1.67×); synthetic 1.00 s → 0.42 s (2.39×) |
| S2 | Prefix-affinity grouping | **NOT DEMONSTRATED** | Requests may share prefixes | Simulator supports it | Affinity produced **identical** makespan/hits to FCFS in our shared-prefix workload; do not claim a gain |
| S3 | Stale-policy trajectories entering an update | Prevented, not waste | Async epochs | Reject by policy version | Unit tests raise on mixed versions |

## 6. Things that looked like waste but are not (or were not provable)

* **vLLM prefix caching upstream**: the serving engine may already reuse the system prompt. We did not have a GPU/vLLM host, so we cannot claim upstream recomputes all prefill; our claim is about the *client-side prompt strategy we measured locally*.
* **Upstream environment forking is already efficient** for its target (kernel CoW). Our filesystem backend is not a replacement; it is a portable fallback.
* **Append-only prompts are not always better**: our 14-turn run kept 88% more context and 13.9 MB of KV, increasing decode attention cost. Compaction is a genuine trade-off.
* **Caching cheap work loses**: on the cheapest third of tasks, all cached modes were slower (0.91–0.95×). The bookkeeping is real.
* **Scheduler affinity**: no gain observed; kept as an option, not a claimed optimization.
