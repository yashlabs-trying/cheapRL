# Reward execution (Phase 5.11 / A8)

**Data**
- End-to-end step logs: `results/phase5/e2e/*/steps.jsonl`, the `verifier` field.
- Summary: `results/phase5/e2e_summary.json`.
- Sandbox batching measurement: SECURITY_REPAIR.md.

## Measured problem

In Phase 4, every reward call started its own `wsl.exe` → bubblewrap → python round trip. That cost about 0.35 s per sample, against about 0.08 s for the program itself. Identical answers were executed again each time.

The Phase 4 e2e spent 6.0 s on reward in 4 steps × 4 samples; the historical run spent 1.2–9.7 s per step.

## Implementation (`cheaprl/training/trainer.py`, `Verifier`, 45 lines)

1. **Batching.** All samples of a step go to the sandbox in one `run_many` call: one WSL round trip. Each job still runs in its own fresh bubblewrap sandbox. No state is shared between generated programs: each gets a private tmpfs `/work`, discarded afterwards.
2. **Content-addressed reuse, within a process.**
   - Key: sha256 of (verifier files, argv, answer file name, answer text, sandbox limits).
   - The verifier is a fixed deterministic program, so the same key implies the same verdict.
   - Transient outcomes (rc 124, 137, −9) are never memoised.
   - The memo is bounded to 200,000 entries (Phase 4 finding F-09: it was unbounded).
   - Nothing is persisted across processes, so there is no cross-run staleness.
3. **Infrastructure failure is never a wrong answer.** `SandboxInfraError` propagates after 4 retries and stops the step.

## Isolation is not weakened

Batching changes only the transport: one `wsl.exe` call carries N job descriptions. Each job is still started by the host-side runner as a separate `unshare` + `bwrap` with its own tmpfs.

`cross_run_state` was tested, and nothing survives from one job to the next (SECURITY_REPAIR.md).

The memo never shares *state* between programs. It reuses only a deterministic verdict for a byte-identical answer.

## Results

| measurement | Phase 4 | Phase 5 |
|---|---|---|
| 16 sandbox jobs, sequential vs batched | 5.53 s | 1.08 s (**5.1×**), identical outputs |
| e2e reward time, 4 steps × 4 samples (median of 5 repeats) | 6.03 s (1 rerun of the Phase 4 code) | 2.15 s |
| answers reused from the memo (e2e run 0) | 0 | 2 of 16 (duplicate answers within or across groups) |

The Phase 4 column is refreshed as the Phase 4 reruns complete (END_TO_END_COMPARISON.md has the final medians).

## Verdict

**GO.** Reward execution is about 2.8× faster end to end, and 5× in a 16-job micro-benchmark, with identical verdicts and no isolation change.

The reuse gain is small at G = 4 (12%). It grows with larger groups and with repeated identical answers late in training, but that growth was not measured.
