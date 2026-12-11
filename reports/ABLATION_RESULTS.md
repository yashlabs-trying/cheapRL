# Ablation Results

Conditions follow the required table. Not all conditions share a workload: engine conditions (A, C, F, G, H, I) use the 40-task interleaved suite; model reuse (D) and training reuse (E) are measured on the model/training workloads where they apply. Mixing them would be dishonest.

| Condition | Configuration | Workload | Result | Verdict |
|---|---|---|---|---|
| **A** | Conventional independent trajectories | 40 tasks, 8 branches, fresh workspace + subprocess each | 283.26 s, 640 subprocesses, 40/40 correct | Baseline |
| **B** | ForkRL upstream | — | **BLOCKED**: requires Linux root, patched CRIU/crun/conmon (`tfork`), btrfs podman store, io_uring sysctls; no Windows/CPU path | Do not fabricate |
| **C** | Environment reuse only (`env`) | same 40 tasks | 273.10 s (−3.6%), 1.048× mean; expensive third 1.164×, cheap third 0.942× | Conditional win |
| **D** | Model reuse only | 14-turn dialogue, Qwen2.5-0.5B | prefill tokens 2382 → 567 (−76.2%); prefill time 32.1 → 10.9 s (2.95×) | Clear win on prefill |
| **E** | Training computation only (packed tree) | tiny fp64 model, 8 branches | 58.3% fewer tokens; backward 158.3 → 31.5 ms (5.03×); gradients equal to 2.1e-14 | Clear win, math verified |
| **F** | Tool/build/test reuse only (`tests`) | same 40 tasks | 233.09 s (−17.7%), 360 subprocesses, 1.144× mean; expensive third 1.476× | Clear win on expensive work |
| **G** | Scheduling only | 32 real items, 3 stages | 5.36 s → 3.20 s (1.67×); synthetic 2.39× | Win when stages are independent |
| **H** | Full proposed system | same 40 tasks | 230.88 s (−18.5%), 360 subprocesses, 40/40 correct, 1.145× mean; expensive third 1.461× | Win on expensive, loss on cheap |
| **I** | Full system with individual optimizations disabled | equals A for engine; component toggles below | 230.9 → 283.3 s when reuse is disabled | Confirms the delta is reuse |

## Component toggles (from the 40-task interleaved run)

| Removed component | Wall sum | Δ vs full | Interpretation |
|---|---:|---:|---|
| nothing (`full`) | 230.88 s | — | 360 subprocesses |
| env reuse (`tests` only) | 233.09 s | +2.2 s | env snapshot/clone saves little on this workload |
| test/build reuse (`env` only) | 273.10 s | +42.2 s | test/build reuse is the dominant engine contributor |
| all reuse (`independent`) | 283.26 s | +52.4 s | — |
| trajectory tree bookkeeping | 230.86 s (`cache`) vs 230.88 s (`full`) | +0.02 s | tree metadata is negligible here |

## Contributions ranked (measured, not guessed)

1. **KV prefix reuse** — 76.2% prefill-token reduction, 2.95× prefill time, 3.63× batched decode at 8 branches.
2. **Test/build reuse** — 17.7% wall reduction and 1.48× on the expensive third; 95.8% hit rate when warm.
3. **Packed training** — 58.3% token reduction and 5.03× backward on the tiny model, with exact gradients.
4. **Environment reuse** — 3.6% overall; 16.4% on the expensive third; a small cost on cheap tasks.
5. **Pipeline overlap** — 67% wall reduction on a real 3-stage workload, but it does not change math or sample efficiency.
6. **Trajectory tree** — ~0.02 s overhead here; it is infrastructure, not a speed feature.
7. **Prefix-affinity scheduling** — **no measured benefit** (identical makespan and hit tokens to FCFS in the simulator). Kept as an option, not a claim.

## Cold vs warm

| Mode | Cold wall | Warm wall | Cold hit | Warm hit |
|---|---:|---:|---:|---:|
| cache | 635.0 s | 86.2 s | 62.5% | 95.8% |
| full | 466.6 s | 104.6 s | 62.5% | 95.8% |

Warm runs reuse everything except the one unique candidate per task. The 8.4× warm speedup is real for repeated evaluation of the same tasks, but it says nothing about first-time exploration. Cold numbers are the honest exploration cost.

## What the ablations do *not* show

* They do not show a GPU speedup; no GPU was available.
* They do not show that ForkRL is slower; upstream could not run.
* They do not show that every optimization is additive; env reuse on cheap tasks is negative.
* They do not show model-quality improvement on real tasks; the real GRPO run regressed (see failure analysis).
