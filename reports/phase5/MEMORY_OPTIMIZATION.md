# Memory optimization (Phase 5.5 / A5–A6)

**Harness:** `scripts/phase5/memory_p5.py`, one fresh process per (config, variant).
- Qwen2.5-0.5B fp32, LoRA r8 on q, k, v, o.
- One shared-prompt group of N responses with P prompt tokens and S response tokens.
- Packed dense GRPO loss; 2 optimizer steps.
- Metric: peak process working set (`psutil` peak_wset). The base RSS after model load is 2,405 MB in every run.
- Raw data: `results/phase5/memory_p5.json`. Gradients: `results/phase5/memory_grads/` (not committed; regenerable).

**Memory guard.** Before each run the harness predicts the peak and skips the run if it would leave less than a margin (600 MB) of system memory free. The spec requires keeping the OS stable on this 15.7 GB laptop, where 1.7–7 GB was free at various times.

## Results

| config (N, P, S) | variant | peak MB | Δ vs unchunked | step s (median of 2) | Δ time | gradient vs unchunked |
|---|---|---|---|---|---|---|
| (8, 256, 64) | unchunked | 5,206 | — | 15.5 | — | reference |
| | chunked loss, 256 MiB | 5,045 | −3% | 15.3 | −1% | rel-L2 8.9e-6, cos 1.0000 |
| | **chunked loss, 64 MiB (default)** | **4,235** | **−19%** | 13.8 | −11% | rel-L2 1.4e-5, cos 1.0000 |
| | chunked + activation ckpt | 3,626 | **−30%** | 23.5 first run; 16.8 rerun | +8% to +52% (host load differed) | rel-L2 6.8e-6, cos 1.0000 (rerun after the seed fix) |
| (8, 1024, 16) | unchunked | 4,996 | — | 19.1 | — | reference |
| | chunked loss, 256 MiB | 5,046 | +1% (noise) | 19.1 | 0% | rel-L2 5.2e-6, cos 1.0000 |
| | chunked loss, 64 MiB | 4,961 | −1% | 16.6 | — | rel-L2 8.8e-6, cos 1.0000 |
| | chunked + activation ckpt | 2,890 | **−42%** | 24.4 | +28% | rel-L2 4.9e-6, cos 1.0000 |
| (8, 256, 256): **BLOCKED in Phase 4** | unchunked | predicted 9,878: skipped by the guard | — | — | — | — |
| | chunked loss | predicted 7,085: skipped by the guard | — | — | — | — |
| | chunked + activation ckpt | **3,791: completes** | −62% vs predicted unchunked | 84.9 | — | no unchunked reference |

Peak minus base (the training working memory) shrinks more in relative terms:
- (8,1024,16): 2,591 → 485 MB (−81%).
- (8,256,64): 2,801 → 1,221 MB (−56%).

## Interpretation

- **Activation checkpointing is the memory lever.** It discards per-layer activations (24 layers × tokens × 896 × several tensors) and recomputes them in backward. The price is 8–52% more update time. The update is about 15% of a training step at this workload (END_TO_END_COMPARISON.md), so e2e cost is roughly 4–8%.
- **The chunked loss bounds the other term,** the 151,936-wide logits. Alone it gives −19% at (8,256,64) with 64 MiB chunks, but almost nothing at 128 response rows (CHUNKED_LOSS.md). Without it, (8,256,256) + checkpointing would still hold 2.5 GB of logits, and the measured 3.8 GB peak would not be reachable.
- **Exactness:** every measured variant matches the unchunked gradient to fp32 rounding (≤ 1.4e-5 relative). In fp64 on the tiny model, chunked equals unchunked to 1e-14.

## Acceptance targets

| target | result | verdict |
|---|---|---|
| (8,256,256) completes within budget | yes: 3.8 GB peak, 85 s per step, on a 15.7 GB laptop with ~6 GB free | **MET** (Phase 4: BLOCKED) |
| 20–30% peak-memory reduction | −30% at (8,256,64) and −42% at (8,1024,16) with chunked + ckpt. Chunked alone with the 64 MiB default: −19% / −1% | **MET by the combination**; chunking alone is close at short shapes |

**Default:** `TrainConfig.activation_checkpointing=False`, because it costs update time and the short-response workload fits. Turn it on for long responses or large N. The chunked loss is always on, at 64 MiB per chunk (changed from 256 MiB after the sensitivity run).
