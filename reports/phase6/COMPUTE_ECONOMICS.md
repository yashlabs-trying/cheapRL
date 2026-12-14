# Compute economics

**Hardware.**
- One laptop: Intel i5-1155G7 (4 cores / 8 threads), 15.7 GB RAM, no GPU, no CUDA.
- Every model ran fp32 on CPU with 4 PyTorch threads. Sandboxed execution ran in WSL bubblewrap.
- **No GPUs were rented, no paid training API was used, and no paid inference was used.** DeepSeek was BLOCKED, so total API spend was $0.

**Sources.** All times below are measured from the logs. The total is from `log.jsonl` `step_s` and eval `summary.json` `wall_s_total` / `cpu_s_total`.

## Training (wall time, measured)

| Stage | Wall | Tokens generated | Notes |
|---|---|---|---|
| Learning-signal diagnostic (30 tasks × 4) | 0.70 h | — | eval-style sampling |
| V1 GRPO, 55 steps | 4.19 h | 141,556 | stopped by the RAM guard |
| V1-continued, steps 56–80 | 1.59 h | 68,019 | |
| SFT demo round-trip (300 demos through sandbox and verifier) | 0.03 h | 0 | |
| SFT, 2 epochs | 1.68 h | 0 | peak RSS 2,556 MB |
| V2 GRPO (dynamic), 25 steps | 2.56 h | 70,517 | |
| V2-ordinary GRPO, 25 steps | 0.99 h | 32,437 | |
| TRL matched, 3 steps | 1.02 h | ~8,034 | separate venv |
| **Training total** | **12.76 h** | | |

## Evaluation (measured)

| | Wall | CPU |
|---|---|---|
| Harness smoke tests, signal, dev/diag evaluations, dev checkpoint selection | 3.55 h | 11.19 h |
| Blind greedy, 6 models | 2.15 h | 6.34 h |
| Blind pass@4, 3 models (base 4,249 s / 14,906 s; SFT 2,000 s / 6,636 s; V2 2,162 s / 7,426 s) | 2.34 h | 8.05 h |
| **Evaluation total** | **8.04 h** | **25.57 h** |

The learning-signal run (0.70 h) appears in both the training and evaluation tables. **Grand total of measured wall time: 12.76 + 8.04 − 0.70 = 20.1 h** on one laptop, excluding benchmark generation and admission (not timed).

**Blind greedy, per model**

| Model | Wall | CPU |
|---|---|---|
| Base | 1,737 s | 5,231 s |
| V1 | 1,905 s | 5,506 s |
| V1-continued | 1,629 s | 5,327 s |
| SFT | 733 s | 2,392 s |
| V2 | 938 s | 2,231 s |
| V2-ordinary | 806 s | 2,123 s |

**Not timed:** benchmark generation, admission (450 tasks × 5 scripts) and validation. They are bounded by the build logs at roughly 1 h, but that is **not measured precisely** and is not included in the totals.

## Cost per useful unit (training)

| Run | Useful groups / h | Useful groups / 10k tokens | Wall per optimizer update |
|---|---|---|---|
| V1 | 3.1 | 0.92 | 22.8 min |
| V1-continued | 2.5 | 0.59 | 23.9 min |
| V2 (dynamic) | 24.2 | 8.79 | 6.4 min |
| V2-ordinary | 41.6 | 12.64 | 2.7 min |

**Cost of each frozen model, from base**

| Model | Total wall | Blind pass@1 |
|---|---|---|
| SFT-only | **1.71 h** (incl. round-trip) | 17/60 |
| V2-ordinary | 2.70 h | 11/60 |
| V2 | 4.27 h | 10/60 |
| V1 | 4.19 h | 2/60 |
| V1-continued | 5.78 h | 2/60 |

**The cheapest model was also the best:** SFT-only cost 1.7 h on a laptop CPU.

## Where the time goes

- **GRPO.** Rollout (autoregressive generation) takes 76–95% of step time:
  - V1: 3.96 h of 4.19 h;
  - V2: 2.08 h of 2.56 h.
- **Other GRPO stages.** Sandbox verification takes 3–6%, and loss/backward 2–18% (it is higher in the SFT-started runs, where most steps carry a gradient).
- **Zero-gradient steps.** cheapRL skips backward on them; 44 of V1's 55 steps had no backward.
- **SFT.** It needs no generation, so all of its time is forward/backward on about 700-token sequences: about 10 s per example pass.

## Inference cost (blind, greedy)

| | Base / V1 | SFT-started models |
|---|---|---|
| Mean generated tokens per task | 217–248 | 71–78 |
| CPU s per task | 87–92 | 35–40 |

The SFT-started models are therefore both more accurate and about 2.3× cheaper per task.

## cheapRL vs TRL (matched 3 steps)

| | cheapRL | TRL |
|---|---|---|
| Time per step | 261 s | 1,228 s |
| Generation throughput | 10.8 tok/s | 5.1 tok/s |

**Measured.** cheapRL used about 4.7× less wall time per step on identical tasks and settings. This comes from:
- a faster rollout path;
- skipping the backward pass when all advantages are zero. TRL spent 664 s on loss computation over three steps, including a step with all-zero advantages.

**Not measured.** Whether cheapRL reaches *equivalent learning* with less compute was not measured. Three steps are far too few to compare what was learned (see FINAL_VERDICT Q15).

## Memory

| Process | Peak RSS |
|---|---|
| Evaluation | 2.8–3.1 GB |
| GRPO | 2.0–2.5 GB |
| SFT | 2.6 GB |

- The OS kept roughly 1.2–4.7 GB available during runs.
- The 1,200 MB free-RAM guard stopped V1 once, at step 55, with no loss of work. No other run reached it; V2's lowest point was 1,240 MB.

## Further accounting required by spec §27

**Training CPU-hours.** Process CPU time was not logged by the training scripts; only wall time was. All training used 4 PyTorch threads plus sandbox processes, so CPU-hours are larger than the wall times above. **They are not reported as a measured number.**

**Tokens that reached no gradient** (generated − trained). This is a proxy for rejected-rollout tokens, because per-group token counts were not logged.

| Run | Wasted / generated | Share |
|---|---|---|
| V1 (55 steps) | 134,535 / 141,556 | 95% |
| V2 | 52,855 / 70,517 | 75% (includes all redraw rounds) |
| V2-ordinary | 19,747 / 32,437 | 61% |

**Verifier executions / memo cache hits.**

| Run | Executions | Cache hits |
|---|---|---|
| V1 | 934 | 5 |
| V2 | 722 | 116 |
| V2-ordinary | 349 | 47 |

- Invalid actions are never executed.
- Infrastructure errors: 0.

**Checkpoint storage.**
- About 101 MB of `.pt` files in `results/phase6/train/`: resumable `ckpt.pt` files (LoRA + AdamW, about 13 MB each) and adapter snapshots (about 4.4 MB each).
- Only the 5 frozen adapters (about 22 MB in total) are committed. Checkpoints and other snapshots are git-ignored and kept locally.
- Base weights (954 MB in the HF cache) are not in git.

**Inference per verified success (blind, greedy).**

| Model | Gen tokens | Wall | Operations | Paid API |
|---|---|---|---|---|
| Base | 6,502 | 868 s | 2.0 | $0 |
| V1 | 7,434 | 953 s | 2.0 | $0 |
| SFT-only | 249 | 43 s | 1.59 | $0 |
| V2 | 467 | 94 s | 1.60 | $0 |

**List-equivalent API cost.** **BLOCKED.** The intended comparison point, DeepSeek, could not be called. No price list was verified in this phase, so no API-equivalent cost is computed for the local runs.

**Amortisation of training cost** (assumptions stated; wall time, the same laptop, base model as the alternative).

*Assumptions.* SFT-only costs 6,156 s of wall time to train (round-trip + SFT). It saves 16.7 s of wall time per attempted task:

| | Wall per task |
|---|---|
| Base | 1,737 s / 60 = 28.9 s |
| SFT-only | 733 s / 60 = 12.2 s |

*Per attempted task.* Training is recovered after about **370 attempted tasks**, from inference time alone.

*Per verified success.* Base needs 868 s and SFT-only 43 s. Base did not reach SFT's extra tasks at all: its 4-sample blind run solved the same 2 tasks as greedy. So on this distribution, no amount of base inference at k ≤ 4 substitutes for the 1.7 h of training.

These figures cover this benchmark distribution only.

## Energy

**Not measured.** No power meter was used, so no energy figure is reported.
