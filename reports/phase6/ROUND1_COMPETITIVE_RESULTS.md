# Round 1 competitive results: base Qwen vs cheapRL-Qwen-Engineer-V1 vs DeepSeek

## Setup

**Benchmark.** First-round diagnostic set: 60 tasks, 12 templates that never appear in training, 5 instances each. Levels: L1 25, L2 5, L3 30. Manifest sha256 `66504801…`.

**Protocol.** Greedy decoding (k = 1, T = 0), max_new 384. Same frozen harness and system prompt for every model. Track A one-shot.

**Models.**
- **Base:** Qwen2.5-Coder-0.5B-Instruct @ `ea3f2471…`.
- **V1:** base + `results/phase6/train/v1/adapter_step055.pt` (ROUND1_TRAINING.md), selected on dev before diag was run.
- **DeepSeek:** **BLOCKED.** No authorized endpoint or key is available (DEEPSEEK_BASELINE.md), so no DeepSeek number exists and none is estimated.
- **Optional local stronger model:** not run. The host's ~2.5 GB free RAM cannot hold a larger model next to the sandbox.

## Results

| Metric | Base | V1 | DeepSeek |
|---|---|---|---|
| Verified pass@1 | **6/60 = 0.100** (Wilson 95% 0.047–0.201) | **11/60 = 0.183** (0.106–0.299) | BLOCKED |
| Pass@k | not measured on diag (greedy only) | not measured | BLOCKED |
| A Python | 3/10 | 3/10 | — |
| B Git | 0/10 | 0/10 | — |
| C SQLite | 0/10 | 0/10 | — |
| D Config | 3/10 | 3/10 | — |
| E Dependencies | 0/10 | **5/10** | — |
| F Workflow | 0/10 | 0/10 | — |
| L1 / L2 / L3 | 6/25, 0/5, 0/30 | 11/25, 0/5, 0/30 | — |
| Invalid action rate | 5.0% | 16.7% | — |
| Truncated (hit 384 tokens) | 41.7% | 36.7% | — |
| Mean generated tokens / task | 237.7 | 250.2 | — |
| Generated tokens per success | 2,377 | 1,364 | — |
| Real operations per valid action (mean; on successes) | 5.91; 1.50 | 6.48; 1.55 | — |
| Retries / recovery | 0 / not applicable (Track A is one-shot by construction) | same | — |
| Wall time (total; per success) | 2,024 s; 337 s | 1,356 s; 123 s | — |
| CPU time (total) | 5,259 s | 4,975 s | — |
| Peak RSS (eval process) | 2,816 MB | 2,830 MB | — |
| API cost | $0 | $0 | — |

**Wall-time comparisons are unreliable.** The base and V1 runs happened at different times on a shared laptop, so the 1.5× wall-time difference partly reflects host load. CPU time is the fairer comparison: it differs by 5%.

## Paired task-level comparison (`scripts/phase6/stats.py base_coder_diag v1_diag`)

| | Count |
|---|---|
| Solved by both | 6 (A7_formatting-00/03/04, D7_rename_key-00/02/03) |
| Solved only by V1 (wins) | **5: E7_stdlib_shadow-00..04** |
| Solved only by base (losses) | **0** |
| Exact McNemar p | 0.0625 |
| Category-stratified paired bootstrap, Δ pass@1 (10k) | +0.083, 95% CI [+0.033, +0.133] |
| Template-cluster bootstrap, Δ (resampling whole templates; added in Round 2 analysis) | +0.083, 95% CI [0.000, +0.250] |
| Greedy outputs identical to base | 35/60 |

## What the measurement shows

**1. V1 improved, but only on one template.**
- All 5 wins are the 5 instances of **one unseen template**, E7_stdlib_shadow. In that template a local `string.py` shadows the standard library and must be renamed.
- Base wrote a new `my_string_helpers.py` containing only `import string` and left the shadowing file in place. V1 emitted `mv string.py my_string_helpers.py` and a `sed` on the import, which the verifier accepts.
- The template never appeared in training. The nearest train behaviours are the `mv`-based D4_move_logs and the rename tasks A3_import_rename and E5_circular_import. This is a transfer of an action pattern to an unseen template, not memorisation.

**2. The task-level bootstrap CI excludes zero, but the evidence is weak.**
- The 5 wins are clustered in one template rather than being 5 independent tasks.
- When whole templates are resampled, the 95% CI is [0.000, +0.250], which touches zero.
- McNemar gives p = 0.0625, which is **not significant at 0.05**.
- The effective sample is closer to 1 template than to 5 tasks.

**3. Dev did not move.** On dev (6 other unseen templates) V1 = base = 2/30, on the same two tasks. Taking dev and diag together, Round 1 RL produced **a small, template-specific improvement**, not broad learning.

**4. Format failures got worse.**
- Invalid actions rose from 5.0% to 16.7% (10 tasks).
- They are concentrated in two templates:
  - **C8_retype (4 tasks):** V1 writes the fix as a ```` ```sql ```` block, which is not an executable action in the harness.
  - **F8_schema_and_code (5 tasks):** V1 answers with a numbered prose plan and no action block.
- On the same tasks base was invalid on only C8_retype-00/02 and on A7_formatting-01, which V1 also gets wrong. Base produced valid (though failing) actions on all 5 F8 tasks.
- This is a measured format regression on 2 unseen templates.

**5. No progress on L2/L3 or on B, C, F.** Every multi-step, git, SQLite or workflow task at L2/L3 remained unsolved for both models.

**6. DeepSeek: no comparison is possible.** This report makes no claim about DeepSeek in either direction.
