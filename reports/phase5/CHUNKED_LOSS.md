# Chunked loss (Phase 5.6)

**Code:** `cheaprl/training/grpo.py`, `token_logprobs` (12 lines).
**Tests:**
- `tests/test_grpo_exact.py::test_chunked_logprobs_exact`
- `test_packed_equals_independent[*-chunked]`

**Data:**
- `results/phase5/memory_p5.json`
- `results/phase5/math_p5.json` (case E)

## Measured problem

The GRPO loss needs log p(token) for every response token. That takes the LM head over a 151,936-word vocabulary for each response row, followed by a log-softmax.

Unchunked, autograd keeps the full [rows × 151,936] fp32 logits plus the log-softmax output: about 1.2 MB per response token. At (8 samples, 256 response tokens) that is 2,048 rows, or 2.5 GB just for logits. This was the dominant reason Phase 4's (8,256,256) run was BLOCKED.

## Algorithm

1. Split the response rows into chunks of `LOGIT_CHUNK_BYTES // (vocab · 4)` rows. With the 64 MiB default that is 110 rows (256 MiB was 441 rows).
2. For each chunk, compute `lm_head → float32 → /T → log_softmax → gather`.
3. Wrap each chunk in `torch.utils.checkpoint(use_reentrant=False)`, so only the chunk's *inputs* (hidden rows) are saved. Logits are recomputed chunk by chunk in backward.

The normalization is the exact full-vocabulary logsumexp of each row, not a sampled-softmax approximation. Chunks are independent rows, so the result is bit-identical in fp64 and agrees to fp32 rounding in fp32.

- Under `torch.no_grad()` (reference and behaviour log-probs), chunks run without checkpointing.
- With `chunk_bytes=None` the code path is the unchunked one, which keeps the ablation honest.

## Correctness

| check | result |
|---|---|
| chunked vs unchunked log-probs, fp64 tiny Qwen | max abs diff ≤ 1e-14 (test) |
| packed + chunked loss and grads vs independent reference (4 shapes) | rel ≤ 1e-12, fp64 (test) |
| math qualification case E (packed, chunked with CHUNK = 2 rows to force many chunks) vs C | ≈ 1e-15, incl. 3-step Adam (MATHEMATICAL_REGRESSION) |
| Qwen2.5-0.5B fp32, (8,256,64): chunked vs unchunked | loss Δ = 0.0, grad rel-L2 8.9e-6, cos 1.0000 |
| Qwen2.5-0.5B fp32, (8,1024,16): chunked vs unchunked | loss Δ = 0.0, grad rel-L2 5.2e-6, cos 1.0000 |

The fp32 differences are summation-order rounding (5–9e-6 relative), the same order as fp32 HF-vs-HF batch noise.

## Cost and benefit, measured alone

Fresh process per run; peak working set; 2 steps each. Times are step medians.

| config (N, P, S) | unchunked | chunked | Δ memory | Δ time |
|---|---|---|---|---|
| (8, 256, 64) | 5,206 MB, 15.5 s | 5,045 MB, 15.3 s | −161 MB (−3%) | −1% |
| (8, 1024, 16) | 4,996 MB, 19.1 s | 5,046 MB, 19.1 s | +50 MB (noise) | 0% |
| (8, 256, 256) | predicted 9.9 GB (not run) | predicted 7.1 GB (not run) | — | — |

**Chunk-size sensitivity** (measured after the table above, same harness):

| config | 64 MiB chunks | Δ memory vs unchunked | step s | grad vs unchunked |
|---|---|---|---|---|
| (8, 256, 64) | 4,235 MB | **−19%** | 13.8 | rel-L2 1.4e-5, cos 1.0000 |
| (8, 1024, 16) | 4,961 MB | −1% | 16.6 | rel-L2 8.8e-6, cos 1.0000 |

With 256 MiB chunks, 512 response rows split into barely two chunks, so the saving was small. 64 MiB chunks (110 rows) recover the −13% Phase 4 saw with 256-position chunks, and more.

**With 256 MiB chunks, chunking alone was small at short responses** (≤ 512 response rows fit in about 2 chunks). The predicted saving grows linearly with response tokens: about 2.8 GB at (8,256,256). The guard did not let either variant run there on this 15.7 GB machine, so that saving is a **prediction, not a measurement**.

The large measured lever is chunked loss **combined with** activation checkpointing (MEMORY_OPTIMIZATION.md). Checkpointing removes the per-layer activations that dominate once logits are bounded.

## Verdict

**GO.** The chunked loss is exact, adds no measurable time, and is required for long responses. **The default was changed from 256 MiB to 64 MiB** on the sensitivity measurement. The e2e runs in END_TO_END_COMPARISON used 256 MiB; chunking rarely triggered there (≤ 512 rows), and the speed effect is measured as nil. It is a single constant, `LOGIT_CHUNK_BYTES`, also exposed as `TrainConfig.logit_chunk_bytes`.
