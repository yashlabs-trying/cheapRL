# GPU Qualification Plan

Status: **not executed**. No GPU was available; no rented or paid GPU was used. Nothing in this report is a GPU performance claim.

## 1. Purpose

Qualify the branch-aware engine on CUDA and against ForkRL where upstream can actually run. The CPU results establish correctness and relative structure; they do not establish GPU speedups.

## 2. Preconditions

* Linux x86_64 host with a CUDA GPU and a working NVIDIA driver.
* vLLM built for the GPU, with prefix caching enabled (paged KV, block hashing).
* For ForkRL: root, btrfs podman graphroot, `tfork` built from `os4agent`, required sysctls, and a separate GPU host or a time-shared GPU for vLLM.
* The same Qwen2.5-0.5B-Instruct (or a larger fixed model) and identical prompts/tokenizers across arms.
* The same 100-task suite and the same seeds; no task edits after seeing results.

## 3. Experiments (in order)

### G1. KV prefix reuse correctness on GPU

* Prefill a prefix, fork 2/4/8/16 branches, decode 8 tokens each.
* Compare greedy tokens and logprobs to full recomputation at `atol=1e-4` (bf16/fp16) and `1e-5` (fp32).
* Record actual prefill tokens via vLLM metrics and a request-level counter; a cache-hit counter alone is insufficient.

### G2. Memory sharing

* Measure GPU KV blocks and host RSS/PSS for: independent branches, shared prefix at fork, after 1, 8, 32 decode steps.
* Success gate: sustained (not just transient) KV memory reduction ≥ 30% at 8 branches, with no correctness failures. The CPU path fails the “sustained” part; a paged backend is expected to pass.

### G3. Throughput and scheduling

* Continuous batching with prefix-affinity admission vs FCFS, with an explicit cache-capacity limit that forces eviction.
* Measure p50/p95/p99 time-to-first-token, decode throughput, queue wait, evictions, starvation.
* Abort the affinity claim if it does not beat FCFS under eviction pressure.

### G4. Training on GPU

* Use the packed tree with the same fp64 equivalence suite first (CPU), then a bf16 GPU run.
* Compare independent vs packed: tokens, forward/backward time, peak memory, gradients (bf16 tolerances), loss curve.
* Gate: gradient cosine similarity > 0.999 and loss difference within bf16 noise; otherwise keep the optimization off by default.

### G5. End-to-end RL

* Real GRPO with LoRA, ≥ 4 epochs, held-out evaluation, multiple seeds.
* Gate: held-out success improves over the initial policy and over a no-training control; otherwise report no improvement.
* Use KL/entropy regularization and a lower LR than the failed CPU run (1e-3 was too high).

### G6. ForkRL comparison

* Run upstream `--system tfork` on OSWorld or WebArena with its intended Qwen3-VL-8B vLLM server.
* Run our portable reproduction on the same tasks; also run our model reuse layer against the same server API if feasible.
* Report: peak/total memory (PSS/cgroup), rollout latency, tool-call latency, training time, task success.
* Label our arm as “portable reproduction”, never as official ForkRL.

## 4. Metrics to collect

Model: prefill tokens computed, prefix tokens reused, decode tokens, forward calls, TTFT, decode latency, KV blocks/bytes, peak memory.
Environment: init/snapshot/restore/branch latency, PSS/cgroup memory, FS usage, tool executions, artifact hit rate.
Training: rollouts/s, steps/s, update time, loss, grad norm, reward, held-out success.
End-to-end: wall time, GPU-seconds, CPU-seconds, peak memory, compute per success, cost per verified improvement (electricity/host time only; no paid API).

## 5. Decision gates

| Gate | Pass condition | If failed |
|---|---|---|
| G1 correctness | logits/tokens match within stated tolerance | block model reuse |
| G2 memory | sustained ≥30% KV reduction at 8 branches | limit claim to compute reuse |
| G3 scheduling | affinity beats FCFS under eviction | remove affinity default |
| G4 training | gradients equivalent, faster | keep packed training off by default |
| G5 RL | held-out improvement over control | no learning claim |
| G6 ForkRL | upstream runs reproducibly | keep comparison BLOCKED |

## 6. Risks

* vLLM’s internal prefix cache may already capture much of the system-prompt reuse, shrinking the measured delta.
* GPU batching changes the decode regime from memory-bound to compute-bound; CPU ratios will not transfer.
* GPU nondeterminism and bf16 reduction order make exact gradient matching impossible; cosine similarity and loss tolerances are the right gates.
* ForkRL setup can fail for kernel/CRIU reasons unrelated to our code; a failed setup is BLOCKED, not a loss for either system.

## 7. Cost

$0 external spend. Use hardware already owned. If a GPU host is not available, this plan remains a plan and the GPU columns stay empty.
