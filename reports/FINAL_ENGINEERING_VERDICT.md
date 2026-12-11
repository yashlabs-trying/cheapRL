# Final Engineering Verdict

## 1. What exactly did we build?

A local, from-scratch branch-aware agent training engine:

* an immutable trajectory tree with fork/append/snapshot/restore/invalidate/release and strict verification;
* a content-addressed artifact store with refcounts, integrity checks, budgets, and LRU eviction;
* sound tool/build/test/experiment reuse with explicit dependency coverage and path-independence audits;
* fork-aware KV prefix caching, three prompt strategies, and prefix-aware batching on a real Qwen2.5-0.5B;
* tree-packed shared-prefix training with a float64-verified gradient-equivalence proof, plus a reference GRPO path and a logged-logprob optimization;
* portable environment backends (in-memory COW, isolated filesystem, Docker detection) and honest probes for CRIU/Firecracker/os4agent;
* a bounded asynchronous pipeline with policy-version rejection;
* a real 100-task engineering benchmark and a 30-task real-model agent evaluation;
* 55 tests and 12 reports with raw JSON.

## 2. Which upstream limitations did we independently verify?

* Synchronous rollout → train → reload loop (`core/loop.py`).
* Per-step sample expansion with full-prefix re-encoding (`core/train_grpo.py:49-57,112-131`).
* One unbatched forward per sample (`:134-140`).
* Old-policy logprob recomputation (`:148-150`).
* Prompt rebuilt every step, 5-action history, renumbered ids (`envs/osworld/agent.py:24,34,245-259`).
* No token logprobs captured at generation (`:289-292`).
* Environment forking requires patched kernel/CRIU/podman/btrfs/root (`core/systems.py`, os4agent README).
* Direct execution on this host is impossible.

The paper’s 43% memory / 51% total / 23% latency claims were **not** verified; upstream cannot run here.

## 3. Which limitations did we eliminate?

* Repeated model prefill through exact token-prefix KV reuse (76.2% fewer prefill tokens on a 14-turn dialogue).
* Shared-prefix training recomputation through tree packing (58.3% fewer tokens at 8 branches, 5.03× backward; 68.9% at 32 branches).
* Repeated old-policy computation through logged logprobs (verified to 7.8e-8 on the real model).
* Repeated build/test execution through content-addressed reuse (95.8% warm hit rate; 1.48× on the expensive third).
* Environment re-initialization through memory COW (2.85 µs/fork) and FS snapshots.
* Pipeline stalls through bounded asynchronous stages (1.67× on a real workload).
* Custom-kernel dependence for the default path (all privileged backends are optional and currently unavailable).

## 4. How much computation did we actually avoid?

| Layer | Measure |
|---|---|
| Model prefill | 2382 → 567 tokens (−76.2%); 32.1 → 10.9 s |
| Batched decode | 1.642 → 0.452 s (3.63×, 8 branches) |
| Training tokens | 180 → 68 at 8 branches (−62.2%); 720 → 224 at 32 (−68.9%) |
| Training backward | 158.3 → 31.5 ms (5.03×, tiny model) |
| Engine wall (40 tasks) | 283.3 → 230.9 s (−18.5%); expensive third 1.46× |
| Engine warm re-eval | 734.8 → 86.2 s (95.8% hit rate) |
| Pipeline | 5.36 → 3.20 s (1.67×) |

## 5. Which optimization contributed the most?

**KV prefix reuse** for model computation (largest token and time reduction), then **test/build reuse** for the engine (the only component with a consistent wall-clock win on expensive tasks). Training packing is mathematically clean and 5× faster on the tiny model, but its real-model wall-clock contribution was not isolated in a full RL run.

## 6. Which optimization failed?

* **Real-model GRPO**: held-out success fell from 10/30 to 4/30 after 2 steps; greedy choice collapsed from A to D. Training path worked; the recipe did not.
* **Prefix-affinity scheduling**: identical makespan and hit tokens to FCFS in the simulator.
* **Caching on cheap tasks**: 0.91–0.95×, i.e. slower.
* **Sustained KV memory sharing**: only transient with the HF cache; 8 branches after one token use 44.6 MB vs 5.3 MB at fork.
* **Scheduler claim**: withdrawn.

## 7. Did training gradients remain mathematically equivalent?

Yes for the packed tree: loss difference 0, max absolute gradient error `2.1e-14`, max logit error `3.3e-16` in float64 across 2–32 branches, unequal lengths/weights, masked observations, and active PPO clipping. Real-model forward logits match within `8.58e-5` (fp32). Real-model gradient equivalence was not run (resource limit); no claim is made.

## 8. Did agents retain or improve task success?

* Benchmark task correctness: 100/100 in every engine mode; zero invalid cache hits, zero contamination observed.
* Real-model held-out agent success: **regressed** (10/30 → 4/30). No improvement claim.
* Tiny-model RL: improved (33.3% → 58.3% token accuracy; 0 → 6/12 exact match), evidence that the learning path works when the signal is learnable.

## 9. Did environment isolation remain intact?

Yes in all tests: child writes never reach the parent; frozen ancestors; hardlink guard; unsafe tar paths rejected; release/refcount checks pass; no cross-branch contamination observed in thousands of operations and 100-task runs. This is test evidence, not a formal proof.

## 10. Which results used real models?

* Qwen2.5-0.5B-Instruct prompt strategies, KV reuse, batched decode, RSS, real packed forward.
* 30-task real-model agent evaluation.
* Real LoRA GRPO (2 steps) with logged-logprob verification.
* Tiny-model results are a real model (from scratch), but small and synthetic.

## 11. Which results are synthetic?

* Pipeline synthetic latency stages (the real pipeline measurement uses real subprocess/CPU work).
* Scheduler simulation (discrete event; labelled synthetic).
* Tiny-model RL task (synthetic target mapping).
* MemoryEnv microbenchmarks (real code, synthetic state).

## 12. Which results require GPU validation?

All absolute latency/throughput numbers, KV memory under paged attention, continuous batching, bf16/fp16 gradient equivalence, end-to-end RL at useful scale, and the ForkRL comparison. CPU speedups must not be presented as CUDA speedups.

## 13. Is our architecture genuinely better than the baseline?

**Conditionally.** On workloads with expensive shared computation: yes on prefill (2.95× time, 76% tokens), training tokens (62% at 8 branches), training backward (5× tiny model), and engine wall time on the expensive third (1.46×). On cheap tasks the bookkeeping makes it slower (0.91–0.95×). There is no universal win, and the real-model RL result is negative.

## 14. What is stopping 10×?

* Fundamental ceilings: prefix reuse is bounded by `(P+U)/U`; training by `shared/total`; engine by unique verification work.
* Irreducible unique work per branch and Python/Windows process startup.
* KV copy-on-append without a paged backend.
* CPU compute/bandwidth and no GPU.
* RL signal sparsity and an unvalidated training recipe.
* Amdahl: after removing shared work, the remaining unique work dominates.

## 15. What must be engineered next?

1. CUDA/vLLM backend with sustained paged KV sharing and real prefix caching.
2. Linux container (Docker/overlay) environment backend; optional CRIU/tfork qualification.
3. Cost-aware cache admission (skip caching cheap operations).
4. Persistent workers and incremental hashing to cut bookkeeping.
5. A real RL recipe (denser reward/curriculum, KL/entropy, lower LR, more epochs, held-out gating).
6. A Linux GPU host to run ForkRL and this engine on identical tasks, with honest memory metrics.

## Component verdicts

| Component | Verdict | Basis |
|---|---|---|
| Artifact store | **GO** | integrity, refcounts, budgets, adversarial tests |
| Trajectory tree | **GO** | invariants, concurrency, snapshots, release |
| Sound tool/build/test cache | **GO** (with cost gate) | 95.8% warm hits, corruption-safe; loses on cheap tasks |
| Memory environment | **GO** | 2.85 µs fork, isolation, freeze |
| Filesystem environment | **CONDITIONAL GO** | correct but 143 ms clone on Windows; needs Linux/overlay |
| KV prefix reuse | **CONDITIONAL GO** | prefill win proven; sustained memory sharing not achieved |
| Packed shared-prefix training | **GO** (math) / **CONDITIONAL GO** (GPU) | fp64 equivalence; GPU timing unmeasured |
| Logged logprobs | **GO** | verified to 7.8e-8 on real model |
| GRPO learning on real tasks | **NO GO** | held-out regression in the tested recipe |
| Pipeline | **CONDITIONAL GO** | 1.67× real; serial bottlenecks remain |
| Prefix-affinity scheduling | **NO GO** (as a claimed win) | no measured benefit |
| Docker/Firecracker/CRIU/os4agent backends | **BLOCKED** | unavailable on host |
| ForkRL direct comparison | **BLOCKED** | unsupported OS/hardware |
| GPU performance claims | **BLOCKED** | no GPU |

## Overall readiness score

**5 / 10.**

The correctness foundation is strong: the tree, cache contracts, KV reuse, and packed-training mathematics are tested and reproducible. The performance claims are real but bounded: 2.95× prefill, 5× training backward on a tiny model, 1.46× engine wall on expensive tasks, and an 18.5% overall engine improvement. The system is not ready for production, has no GPU evidence, cannot run ForkRL for comparison, loses on cheap tasks, and its one real-model RL run regressed. A 10/10 would require GPU qualification, a working privileged environment backend, a real RL recipe, and direct upstream comparison under identical workloads.
