# Upstream Reverse Engineering: ForkRL / BunshinRL

## 1. Provenance and correspondence

| Item | Value |
|---|---|
| Repository | https://github.com/WukLab/ForkRL |
| Commit inspected | `f1a682576d142c231c0c0feb62bbda9a9834d6d6` (2026-11-14, "Initial commit") |
| License | MIT (Copyright 2026 WukLab) |
| Environment stack | https://github.com/WukLab/os4agent at `c3d7c8523a3a80a942de9b8a9c2443be02bb6a48` |
| Paper | arXiv 2611.10453, *BunshinRL: Whole-Workspace Forking for Agentic Reinforcement Learning Rollouts* (2026-11-07) |
| Paper ↔ repo | Yes, the README links this paper and describes the same three techniques (memory sharing, tool-prefix caching, speculative tool execution). The repository is the artifact for BunshinRL; "ForkRL" is the repository/product name. |
| Reproduce checkout | `git clone https://github.com/WukLab/ForkRL && git checkout f1a682576d142c231c0c0feb62bbda9a9834d6d6` |

The upstream source is kept unmodified in `../cheapRL-upstreams/ForkRL` and `../cheapRL-upstreams/os4agent` (outside this repository). Our implementation lives in this repository and does not modify the checkout.

## 2. What upstream actually is

BunshinRL is a **rollout system for GUI/web agents**, not a general training engine. It assumes:

* Linux x86_64 with root;
* podman + a patched CRIU/crun/conmon (`tfork`) and, optionally, a custom Linux kernel with a copy-on-write page cache;
* btrfs as podman's graph root, and specific `sysctl` settings (`kernel.io_uring_disabled=2`, `fs.nr_open`, inotify limits) — `core/systems.py:515-518`, `setup/build_tfork.sh`;
* a GPU host running vLLM, reached over SSH, for the policy (`core/loop.py:1-16,137-158`, `setup/pod_serve.sh`);
* OSWorld or WebArena container images (`envs/*/run.sh`).

There is **no Windows, CPU-only, or kernel-independent path**. This makes a direct local benchmark comparison BLOCKED on the development host (Windows 11, i5-1155G7, no Docker; WSL2 has no tfork kernel modules and no btrfs podman store). We report this as BLOCKED rather than substituting a fabricated comparison.

## 3. Execution lifecycle (verified by reading the source)

### 3.1 Outer loop (one GRPO epoch)

`core/loop.py:104-178` is a strictly synchronous epoch:

1. `sudo rm -rf traces/<exp>_e<e>` (`:111`).
2. Run `envs/<env>/run.sh` as a subprocess; wait for the rollout batch (`:112-126`).
3. `rsync` only `chat.jsonl` and `result.txt` to the GPU pod (`:131-135`).
4. SSH into the pod and run **one** `train_grpo.py` update (`:137-144`).
5. Stop/restart vLLM or hot-load a LoRA adapter (`:142-155,167-169`).
6. Copy the adapter back (`:170-176`) and continue.

There is no overlap between rollout generation, data preparation, training, and policy publication. Policy versions are implicit: the next epoch's server name encodes the epoch (`:102,177`).

### 3.2 Per-task group

`core/main.py:959` (`rollout`) and its caller start one source environment per task, run setup, then fork the environment into N copies; each copy runs one rollout. For `tfork`, memory pages are shared CoW; for `criu`, checkpoints are restored; for `none`, every rollout boots its own environment.

The hot loop (`core/main.py:994-1120+`) per step:

* asks the agent for an action (`:1014`), which calls the model server;
* executes the action in the environment (or a speculated fork);
* computes `action_key` and `exact_key` (`:1040-1041`) for caches;
* optionally consults the tree/prefix cache (`:1077`), the screen cache (`:1013-1027`), or speculative execution (`:1007-1011`).

Tool-prefix caching maps `(system, task, exact actions so far)` to a live clone or a disk checkpoint (`core/prefix_tree.py:33-83,86-295`). The unit of reuse is an **environment state**, not a model prefix. Tree entries are admitted by visited-path cost and evicted by LRU/LFU/GDSF within a memory budget (`core/prefix_tree.py:243-273`).

### 3.3 Agent prompt construction

`envs/osworld/agent.py:245-259` reconstructs the prompt **from scratch every step**:

```
system prompt
+ "Task: <instruction>"
+ "Previous actions:" last A11Y_HISTORY (=5, `:24`) history lines
+ the entire current accessibility tree (up to 400 rows, `:23`)
+ "Next action?"
```

Element ids are renumbered every step (`:34`), so the observation text changes wholesale; only the system prompt and task line are stable. No token prefix is retained, no KV cache is addressed, and no token-level logprobs are logged (`:289-292` logs only prompt/completion token counts).

### 3.4 Training data preparation

`core/train_grpo.py:36-57` expands **every policy step of every rollout into a separate sample**. Each sample re-encodes the entire conversation prefix plus that step's response (`:112-131`). For an S-step rollout this is O(S²) encoding work and O(S²) prefill tokens across the group.

Then `:134-140` (`logp`) runs **one forward pass per sample**, with no batching, no packing, and no padding policy. Old-policy logprobs are computed in a separate full pass over all samples before training (`:148-150`), even though the serving engine had the probabilities when it generated the tokens.

Training itself (`:151-180`) accumulates gradients sample by sample, divides by the minibatch token count, clips PPO ratio at 0.2, and takes one AdamW step per minibatch. LoRA targets language-model linears (`:98-100`).

### 3.5 Memory and GPU ownership

* Environment memory is owned by podman/CRIU; clones share pages until written (`core/systems.py:187-290`). `Mem` samples PSS/cgroup counters (`:92-154`).
* Model weights and KV cache live in vLLM on the GPU host; the rollout host only holds trajectories and images.
* Training loads a fresh base model and LoRA adapter on the GPU host each epoch (`train_grpo.py:91-100`), enables gradient checkpointing, and disables KV cache.

## 4. Independently verified limitations

| # | Limitation | Evidence | Verified? |
|---|---|---|---|
| U1 | Fully synchronous rollout → train → reload loop; no overlap | `core/loop.py:104-178` | Yes (code) |
| U2 | Per-step sample expansion duplicates shared prefixes | `core/train_grpo.py:49-57,112-131` | Yes (code; quantified by our token model) |
| U3 | Training does one unbatched forward per sample | `core/train_grpo.py:134-140` | Yes (code) |
| U4 | Old-policy probabilities recomputed in full after rollout | `core/train_grpo.py:148-150` | Yes (code) |
| U5 | Prompt rebuilt every step with a 5-action window; ids renumbered | `envs/osworld/agent.py:24,34,245-259` | Yes (code) |
| U6 | No token-level logprobs captured at generation time | `envs/osworld/agent.py:289-292` | Yes (code) |
| U7 | Environment forking requires patched kernel/CRIU/podman/btrfs/root | `core/systems.py:187-290,515-518`; `os4agent/README.md` | Yes (docs + code) |
| U8 | Direct execution on Windows/CPU is impossible | requirements above; no fallback path | Yes (attempted; BLOCKED) |
| U9 | Paper's 43%/51%/23% memory/latency claims | arXiv abstract | **Not independently verified** (BLOCKED); numbers are not reused in our reports |

## 5. Execution / data-flow diagrams (derived)

```
Task group
  ├─ boot source env ── setup ── fork N (tfork/CRIU)
  │        └─ per rollout: [LLM step → tool step]* → reward
  └─ aggregate chat.jsonl + result.txt
         └─ rsync to GPU pod
               └─ build samples: one per agent step (prefix re-encoded)
                     └─ old logprobs: one forward per sample
                           └─ GRPO minibatches: one forward+backward per sample
                                 └─ LoRA save → vLLM reload → next epoch
```

Memory ownership: environment pages (kernel/CRIU) · image bytes (rollout host) · base model + KV (vLLM host) · LoRA + activations (trainer). Our engine instead co-locates model/KV/tree on one host for local validation, which is a deliberate scope change, not a drop-in replacement.

## 6. What this means for our design

Upstream optimizes **environment** reuse with kernel-level forking and **tool-prefix** reuse with environment snapshots. It does **not** optimize model prefill/KV reuse, training-time prefix reuse, or pipeline overlap, and it requires a privileged Linux substrate.

Our engine targets the complementary space:

1. a portable, host-independent trajectory tree and artifact store;
2. model-level prefix/KV reuse and packed shared-prefix training with a correctness proof;
3. content-addressed build/test/tool reuse with explicit dependency contracts;
4. asynchronous, bounded, policy-versioned scheduling;
5. environment backends that work without a custom kernel, with privileged backends detected but never required.

Direct apples-to-apples comparison with upstream on this host is BLOCKED. We compare against a **portable reproduction of its semantics** (independent trajectories, synchronous loop, per-sample forwards) and never label those numbers as an official ForkRL benchmark.
