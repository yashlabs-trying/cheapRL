# Remaining Bottlenecks (ranked)

Ranking is by measured or directly estimated impact on the local workload, not by novelty.

## 1. CPU inference is the hard wall (dominant)

Qwen2.5-0.5B fp32 on 4 cores: ~1.1 s per prefill of a few hundred tokens, ~0.2 s per decode token in our loop, 1.28 GB RSS for weights. Even perfect reuse cannot remove the prefill of genuinely new tokens or the decode reads. On a GPU, prefill becomes compute-bound and decode memory-bound in a different ratio; every number here must be re-measured there.

**Next:** vLLM/CUDA backend with paged attention and real prefix caching; quantized weights for local CPU experiments.

## 2. KV copy-on-append (memory and bandwidth)

HF `DynamicCache` concatenates on every append. At fork, 8 branches share 5.3 MB; after one token they hold 44.6 MB. This is a bandwidth and memory tax on long branches, and it limits the memory claim to transient sharing.

**Next:** chunked KV blocks with copy-on-write at the attention backend, or a vLLM `BlockManager` integration. Do not claim sustained KV sharing before this exists.

## 3. Unique verification work (Amdahl)

In the 40-task suite, 4 of 8 branches are unique (candidate, cosmetic, broken, root). Test reuse cannot remove them. The expensive-third speedup (1.46×) is close to the ceiling of removing only duplicate/shared work.

**Next:** parallelize unique verifications across cores; predict and skip doomed branches (speculation) only with a verified fallback.

## 4. Windows process and filesystem overhead

Subprocess startup ~100–200 ms; snapshot 33 ms; clone/restore ~143 ms for 40 files. On cheap tasks this exceeds the saved work (0.91–0.95×). The filesystem backend is the weakest environment backend.

**Next:** persistent worker processes instead of per-check subprocesses; overlayfs/reflink snapshots on Linux; warm workspace pool.

## 5. Cache bookkeeping

Full-tree hashing plus SQLite lookups cost 7–11 ms per branch. Fine for expensive tasks, fatal for microsecond tasks.

**Next:** cost-aware admission (measure or estimate the operation; bypass below a threshold); incremental tree hashing; in-memory index for hot keys.

## 6. GRPO signal efficiency

136/200 tiny-model steps had zero reward variance; the real-model run had 1 of 8 groups with variance and regressed after 2 steps. The optimizer worked; the data did not.

**Next:** denser rewards or curriculum, larger groups, KL/entropy regularization, lower LR, more updates, held-out-gated checkpoint selection. This is an RL problem, not an infrastructure problem.

## 7. Real-model training memory and speed

A 0.5B LoRA backward still backprops through the frozen base. Two steps took ~20 s; a 30-task/2-epoch run is feasible, a meaningful RL run is not at this scale on CPU. LoRA rank 4 on q/v is a small adapter; full-model or larger-rank experiments need a GPU.

**Next:** GPU + PEFT/bitsandbytes, gradient checkpointing, larger effective batch.

## 8. No privileged environment backend

Docker, Firecracker, CRIU, and os4agent/tfork are unavailable. The portable backend is honest but does not reproduce OSWorld/WebArena fidelity or kernel-level memory sharing.

**Next:** qualify Docker on a Linux host (image-layer sharing, overlay workspace clone); then CRIU/tfork only if the host supports it. Keep them optional.

## 9. ForkRL comparison is blocked

No Linux root/patched kernel/btrfs/GPU. The architectural reproduction is compared instead, clearly labelled. A direct comparison needs a Linux GPU host with the exact upstream setup.

**Next:** provision a Linux host, run upstream `--system tfork` and our portable equivalent on identical tasks; report memory (PSS/cgroup), rollout latency, and training time.

## 10. Multi-host / distributed execution

Only local threads/processes were tested. Artifact publication is idempotent by content hash, but there is no network protocol, failure recovery across hosts, or distributed cache.

**Next:** a minimal content-addressed artifact server and worker registration; test with two local processes before claiming any distribution.
