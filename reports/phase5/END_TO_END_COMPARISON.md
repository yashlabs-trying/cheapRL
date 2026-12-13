# End-to-end comparison: the exact Phase 4 retest (Phase 5.13)

**Workload.** The Phase 4 `grpo_freetext` workload:
- Qwen2.5-0.5B-Instruct fp32 + LoRA r8 (q, k, v, o), on the free-text executable train split;
- G = 4, T = 1.0, max_new 128, lr 1e-5, 4 optimizer steps, seed 0;
- rewards from the bubblewrap sandbox; 4 CPU threads; same machine.

**Systems.** Runs were sequential, never simultaneous, each preceded by a free-memory check (≥ 3 GB).
- **Phase 4** = commit `165c9b9`, run from a `git archive` export (`results/phase5/phase4_src`).
- **Phase 5** = this branch (`scripts/phase5/e2e_p5.py`).
- **TRL** = `GRPOTrainer` 1.21.0.dev0 with the matched recipe (`scripts/qualification/trl_grpo_freetext.py`).

**Data:**
- Summary: `results/phase5/e2e_summary.json`, from `scripts/phase5/e2e_summary.py`.
- Per run: `results/phase5/e2e/<system>_r<i>/steps.jsonl` and `run_summary.json`.

## Train wall time (excludes model load)

| system | prompts / step | repeats | runs (s) | **median** | IQR | CV |
|---|---|---|---|---|---|---|
| Phase 4 repaired | 1 | 5 | 111.8, 117.2, 167.7, 113.5, 106.3 | **113.5** | 33.4 | 18% |
| Phase 5 | 1 | 5 | 109.1, 92.0, 87.0, 88.5, 89.0 | **89.0** | 12.8 | 9% |
| TRL matched | 1 | 5 | 217.3, 231.7, 207.4, 226.6, 203.2 | **217.3** | 23.9 | 5% |
| Phase 4 repaired | 4 | 3 | 428.4, 461.5, 415.0 | **428.4** | 46.5 | 5% |
| Phase 5 | 4 | 3 | 334.2, 346.8, 293.4 | **334.2** | 53.4 | 7% |

Repeats are deterministic: identical rewards in every repeat of every system. The spread is therefore host-load noise only.

The 167.7 s Phase 4 outlier coincided with a free-memory dip on the host. Phase 4 r2 at 4 prompts/step overlapped about 1 minute of a single-threaded unit-test run. It was the fastest of its three runs, so the median is unaffected.

## Ratios (medians)

| comparison | train wall | wall per generated token |
|---|---|---|
| Phase 5 vs Phase 4, 1 prompt/step | **1.28×** (113.5 → 89.0 s) | 1.30× |
| Phase 5 vs Phase 4, 4 prompts/step | **1.28×** (428.4 → 334.2 s) | 1.31× |
| Phase 5 vs TRL, 1 prompt/step | **2.44×** (217.3 → 89.0 s) | — (TRL counts prompt + completion tokens together) |

## Stage breakdown (sum over 4 steps, medians)

| stage | Phase 4 ×1 | Phase 5 ×1 | TRL ×1 | Phase 4 ×4 | Phase 5 ×4 |
|---|---|---|---|---|---|
| rollout (generation) | 99.2 | **65.2** | 107.5 | 366.2 | **255.8** |
| rollout tok/s | 5.36 | **8.34** | — | 8.61 | **12.58** |
| reward (sandbox) | 6.78 | **2.15** | 5.59 | 20.75 | **3.81** |
| KL monitor (ref forward, `kl_every=1`) | — | 6.25 | — | — | 21.3 |
| update (forward + backward + optimizer) | 7.23 | 14.79 | 100.6 | 40.9 | 52.5 |
| update s per 1k trained tokens | 47.3 (approx.) | 37.1 | — | 28.6 (approx.) | 37.4 |
| groups that produced an update | 1 of 4 | 2 of 4 | 4 steps (zero-variance steps still run backward) | 4 | 4 |

The Phase 4 trained-token counts are reconstructed from its logs (mean length × G × mixed groups), so its per-token update rate is approximate.

## What the numbers say

1. **Rollout: 1.43–1.56× faster end to end.** In isolation the micro-benchmarks reach 2.1–2.6× at fixed lengths. Inside training, rollouts are short and variable-length; at 1 prompt per step there is only one group to batch, and many responses end early.
2. **Reward execution: 3.2–5.4× faster.** One sandbox round trip per step, plus verdict reuse.
3. **The update is not faster.** At 1 prompt per step Phase 5 trained about twice as many tokens: different samples, 2 useful groups vs 1. Per trained token the Phase 5 update is in the same range as Phase 4: 37 vs 29–47 s per 1k tokens, with the Phase 4 figure approximate.
   - The packed dense loss is the same algorithm in both. Chunking adds no measurable cost (CHUNKED_LOSS.md).
   - **No update-speed claim is made.**
4. **The KL monitor costs 6–7% of train wall** at `kl_every=1`, which is what these runs used. That is a diagnostic Phase 4 did not have. Production default is now `kl_every=10`, which brings the overhead under 1%.
5. **Against TRL**, the 2.44× comes from three sources:
   - TRL's update is 6.8× slower: it runs a full backward even for zero-variance groups, and the Trainer/Accelerate overhead adds to it.
   - Its rollout is 1.65× slower.
   - Its per-sample reward calls are slower.

## Acceptance targets (proposed in the spec)

| target | result | verdict |
|---|---|---|
| e2e ≥ 1.5× over Phase 4 | 1.28× (both configs) | **NOT MET** |
| e2e ≥ 2× over TRL | 2.44× | **MET** (CPU, 0.5B, this workload) |
| rollout ≥ 2× over Phase 4 | 2.1–2.6× micro-benchmark (fixed length, n ≥ 4 groups); 1.43–1.56× inside training | **PARTIAL**: met only in isolation |

Model load is excluded from all walls. Load times: Phase 5 45–73 s, Phase 4 31–69 s, TRL 4.8 s (TRL's process reads a warm page cache). Load is dominated by the shared Hugging Face snapshot read from OneDrive, not by either framework.
