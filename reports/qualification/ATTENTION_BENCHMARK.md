# Attention and packed-training benchmark

**Data**
- Raw: `results/qualification/attention_rows.jsonl`.
- Chrome traces: `results/qualification/trace_{mode}_{N}_{P}_{S}.json`.
- Earlier sweeps: `results/repair/tree_attention_rows.jsonl`.

**Reproduce**
- `python scripts/qualification/attention_qual.py profile N,P,S dense|tree`
- `python scripts/qualification/attention_qual.py memory N,P,S dense|tree [chunk]`

**Setup**
- Qwen2.5-0.5B fp32, LoRA r8 on q/k/v/o (1.08M trainable), CPU, 4 threads.
- One group per forward; one process per measurement.

## Per-component time (second of two warm iterations, seconds)

| component | dense 8×(256+64) | tree 8×(256+64) | dense 8×(1024+16) | tree 8×(1024+16) |
|---|---|---|---|---|
| mask construction / packing | 0.00 | 0.00 | 0.01 | 0.00 |
| forward trunk (all layers) | 6.19 | 6.28 | 13.04 | 15.75 |
| – of which attention modules | 1.66 | 1.87 | 3.89 | 4.72 |
| – of which MLP modules | 4.32 | 4.19 | 8.81 | 10.61 |
| LM head + log-softmax (scored positions only) | 1.29 | 1.44 | 0.46 | 0.57 |
| GRPO objective | 0.00 | 0.00 | 0.00 | 0.01 |
| backward | 9.67 | **18.44** | 17.03 | 17.12 |
| optimizer (AdamW, LoRA) | 0.06 | 0.22 | 0.07 | 0.05 |
| **total** | **17.2** | 26.4 | **30.6** | 33.5 |

**PyTorch profiler, dense 8×(256+64), self-CPU time:**
- `aten::mm` 67.9%
- flash-attention CPU forward + backward 9.7%
- elementwise mul 5.4%
- `addmm` 1.7%
- everything else < 1.3% each

**What the profile shows:**
- **Training is matmul-bound.** MLP is 2.3–2.6× attention in the forward pass.
- **Backward is 1.3–1.6× forward for dense.**
- **The tree path's backward was 1.9× slower at S=64.** Segmented attention backward through Python-level per-segment ops costs more than the dense mask it avoids.
- **Optimizations aimed at attention can save at most about 10–15% of step time at these sizes.**

## Dense / tree threshold

- **Current rule:** `choose_mode` uses dense when the fp32 T×T mask is ≤ 256 MB, which is T ≤ 8,192.
- **Mask is negligible at feasible sizes.** At T = 2,304 (the crash config) the mask is 21 MB.
- **Tree loses on both axes at the largest feasible size.** It used *more* peak memory there (7.5 GB vs 6.3 GB working set; see below), and it was slower in 10/11 configs earlier plus both configs here.
- **The threshold cannot be reached on this machine.** At T = 8,192, trunk activations alone would be about 14 GB (≈ 1.7 MB/token, measured).
- **Recommendation:** on CPU the tree path is never the better choice in a configuration this hardware can run. Keep dense; the tree path is a removal candidate (see FINAL_VERDICT).

## The (8,256,256) crash, measured stage by stage

T = 256 + 8·256 = 2,304 tokens; 2,048 scored tokens.

| stage | dense, chunked loss (256) | tree, chunked loss (256) |
|---|---|---|
| after model load | 2,406 MB RSS / 2,411 MB peak working set | 2,407 / 2,407 |
| pack + mask | 2,428 / 2,428 | 2,407 / 2,407 |
| forward trunk | 5,557 / **6,311** (system free: 508 MB) | paged out / **7,514** (system free: 163 MB) |
| LM head + log-softmax (chunked) | no new peak | no new peak |
| backward done | 2,008 / 6,311 | 2,193 / 7,514 |
| wall time (forward / backward) | 29.1 s / 53.8 s | 32.0 s / 58.5 s |

The **unchunked** dense run was stopped before execution by the predeclared guard: predicted logit memory 4.64 GiB against 2.86 GiB available. This is the graceful stop the protocol requires; no uncontrolled exhaustion occurred.

**Root cause.** Two terms add up:
1. Trunk activations saved for backward: about 3.9 GB over the model (1.7 MB/token × 2,304 tokens).
2. Full-vocabulary logits: 2,048 × 151,936 × 4 B = 1.16 GiB. The temperature-scaled copy, the exp/logsumexp buffers and the gradient multiply this to about 4.6 GiB (F-11).

Together, about 8.5 GB above the 2.4 GB model, against 3–5 GB free on this host. The dense mask (21 MB) is irrelevant.

## Controlled experiment: chunked loss

The LM head and log-softmax run in 256-position chunks under `torch.utils.checkpoint` (recomputed in backward). This is harness code; production is unchanged.

| metric | chunked vs unchunked |
|---|---|
| correctness at (8,256,64) | loss identical (Δ = 0.0); gradient relative difference 1.16e-5 (fp32 recompute noise; the same order as dense vs independent, 1.1e-5) |
| peak memory at (8,256,64) | 4,559 MB vs 5,214 MB (**−655 MB, −13%**) |
| (8,256,256) | **completes**; the unchunked path cannot run on this host |
| cost | LM head is recomputed in backward; about +1.3 s at S=64 (+7%) |

## Verdict

- **Packed dense: GO.** It is exact, 3–9× faster than independent (Phase 3, reproduced in the e2e timings) and the simplest path.
- **Tree: NO GO on CPU.** It is never faster or smaller in a feasible configuration.
- **Chunked loss: a recommended adoption.** It is a small, exact-to-fp32 change that removes the logit term behind the (8,256,256) failure.
- **Large groups also need activation checkpointing.** Trunk activations are the larger term; checkpointing the trunk is the next lever. It was not tested here.
