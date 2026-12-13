# Baseline reproduction (Phase 5.1)

**Baseline:** commit `165c9b9` (branch `qualification/industry-benchmark`).
- Phase 5 work is on `phase5/optimization-and-learning`, created from it.
- The frozen reference `cheapRL` at `90fd51a` was not touched.
- Every Phase 4 result file and report under `results/qualification/` and `reports/qualification/` is kept unchanged. Phase 5 writes only to `results/phase5/` and `reports/phase5/`.

To rerun Phase 4 code exactly, `scripts/phase5/qualify_p5.py p4_export` extracts `165c9b9` with `git archive` into `results/phase5/phase4_src/` (read-only use). The Phase 4 e2e is executed from there.

## Reproduced

| item | Phase 4 recorded | Phase 5 rerun | reproduced? |
|---|---|---|---|
| fast test suite (`-m "not slow and not model"`) | 66 passed | 66 passed, 10 deselected (`results/phase5/pytest_before.txt`) | yes |
| architecture | — | 5,601 lines, 31 files, 4 GRPO loss implementations, mandatory `numpy`, import latency 7.9 s median (`arch_before.json`) | baseline recorded |
| e2e GRPO, Phase 4 code, 4 steps × 1 group × G=4 (seed 0) | 117.9 s train wall (1 run) | **113.5 s median of 5**: 111.8, 117.2, 167.7, 113.5, 106.3; CV 18%; identical rewards in all 5 | yes; the single Phase 4 number sits inside the spread. The 167.7 s outlier coincides with a free-memory dip on the host. |
| cache bench, no-cache mode (A), 100 tasks | 636.5 s | 669.1 s | yes, +5% (host load) |
| Phase 4 rollout path (`phase4_sample_group`, verbatim copy) | KV_CACHE / SCHED numbers | 9.5–17.6 tok/s on train-task prompts | rerun as baseline A (ROLLOUT_OPTIMIZATION) |
| math qualification (TRL, independent, dense packed) | all pass | all pass, same tolerances (MATHEMATICAL_REGRESSION) | yes |
| sandbox attack suite (12 attacks) | 11 contained, file flood 200k files | 12 contained; file flood capped by the new inode limit | yes, plus the fix |
| cache adversarial suite | false hits: ignored dir, undeclared env, outside-tree, read-only lie | Phase 5 code: only outside-tree and read-only lie (out of contract) | baseline failure classes confirmed, then fixed |

## Environment

- **Software:** Windows 11, Python 3.13.15, torch 2.14.0+cpu, transformers 5.17.0.
- **Hardware:** Intel i5-1155G7 (4C/8T), 15.7 GB RAM. Free RAM varied between 1.7 and 7 GB during the session, because other applications and the user's own WSL work (a Rust build) were running.
- **Model:** Qwen2.5-0.5B-Instruct `7ae557604adf67be50417f59c2c2f167def9a775`, fp32.
- **WSL2 Ubuntu:** bubblewrap 0.11.1. vLLM CPU 0.35.0 in `~/vllm-qual/.venv`. TRL in `../competitors/.venv-trl`.

**Variance policy:** every timing in Phase 5 is a median of ≥ 3 repeats, ≥ 5 for the end-to-end retest, reported with min, max and IQR or CV. Ratios are taken only between runs interleaved or executed back to back under the same conditions.
