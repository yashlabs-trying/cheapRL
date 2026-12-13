# Rollout optimization (Phase 5.4 / A3, A4)

**Data**
- `results/phase5/rollout_bench.json` (Phase 4 path vs Phase 5 batched path) and `results/phase5/compact_bench.json` (finished-row compaction on/off).
- Scripts: `scripts/phase5/rollout_bench.py` and `scripts/phase5/compact_bench.py`.
- Phase 4 baseline: `phase4_sample_group`, copied verbatim from `165c9b9` (`agent_rl.sample_group(shared=True)` + `segkv`). The segmented-KV module survives only as a script-local baseline: `scripts/phase5/_phase4_segkv.py`.

**Setup:** Qwen2.5-0.5B-Instruct fp32, CPU, 4 threads. Prompts are the train-task chat prompts (60–130 tokens). T = 1.0. 3 repeats; medians reported.
- **fixed** = generate exactly S tokens.
- **eos** = stop at EOS. This is the real GRPO workload.

## Measured problem

Phase 4 decoded one GRPO group at a time: a Python loop issuing one model call per token for G rows, plus a per-branch generator and per-element `int()` (F-13).

CPU decoding of a 0.5B model is bound by reading the 2 GB of weights. A forward of 16 rows costs little more than a forward of 4, so Phase 4 left most of the available throughput unused.

## Implementation (`cheaprl/inference/rollout.py`, 110 lines; replaces `segkv.py` 183, `kv.py` 248 and the decode loops in `agent_rl.py` and `LocalModel.generate`)

1. Left-pad n prompts and **prefill once**, with explicit `position_ids` so padding does not shift positions. Use `logits_to_keep=1`: without it the prefill returns n·L·V fp32 logits, measured at about 700 MB extra RSS at n = 8.
2. `DynamicCache.batch_repeat_interleave(G)`: one KV row per branch.
3. One batched decode step per token for all n·G rows. Sampling is vectorized (a single generator) and the behaviour log-prob comes from the sampled distribution.
4. **Finished-row compaction** (the length-aware batching item): once finished rows make up ≥ 25% of the rows still decoding, they are removed with `DynamicCache.batch_select_indices`. Only already-generated tokens are used; no future-length information.

## Correctness

| check | result |
|---|---|
| greedy vs raw HF `generate` (one sequence at a time; `repetition_penalty=1.0`, no top-k/top-p) | **token-identical**, 4 prompts × 3 copies |
| greedy, compaction on vs off | **token-identical** (3 compactions, decode slots 768 → 382) |
| behaviour log-probs vs training recompute (`packed_logprobs`) | max abs 6.4e-5 (Phase 4 path 2.5e-5); both are fp32 kernel noise |
| padded vs unpadded prefill | max abs logit 3–6e-5; argmax identical |
| tiny-model compaction exactness | `tests/test_trainer.py::test_rollout_compaction_is_exact_for_greedy` |

**Gotcha found:** Qwen's `generation_config` sets `repetition_penalty=1.1`, `top_k=20`, `top_p=0.8` and `temperature=0.7`. HF `generate` applies the repetition penalty even with `do_sample=False`.

The first greedy check therefore failed against a *penalised* reference; it was not a cheapRL bug. Every cheapRL path samples from the raw policy: GRPO needs the behaviour log-probs of the distribution it actually samples.

## Throughput: Phase 4 (A) vs Phase 5 batched (B), no compaction

| n prompts × G, S | mode | A tok/s | B tok/s | B/A | A RSS MB | B RSS MB |
|---|---|---|---|---|---|---|
| 1 × 4, 128 | fixed | 9.48 | 10.34 | 1.09× | 1,978 | 1,961 |
| 1 × 4, 128 | eos | 6.76 | 10.76 | 1.59× | 1,976 | 1,968 |
| 4 × 4, 128 | fixed | 9.62 | 20.29 | **2.11×** | 2,002 | 2,068 |
| 4 × 4, 128 | eos | 7.82 | 10.87 | 1.39× | 2,072 | 2,068 |
| 8 × 4, 64 | fixed | 11.08 | 28.58 | **2.58×** | 2,073 | 2,772* |
| 8 × 4, 64 | eos | 9.63 | 22.28 | **2.31×** | 2,009 | 2,777* |
| 2 × 8, 64 | fixed | 17.55 | 31.85 | 1.81× | 2,093 | 2,172 |
| 2 × 8, 64 | eos | 15.41 | 22.71 | 1.47× | 2,095 | 2,174 |

\* Measured before the `logits_to_keep=1` fix. The extra ~700 MB was the prefill's full logits; it is removed now.

- **One group per batch** (Phase 4's e2e shape, prompts_per_step = 1): about 1.1–1.6×. The gain there comes from removing per-branch Python work, not from batching.
- **Several groups per batch:** 2.1–2.6×. The lever is decoding several GRPO groups in one forward.

## Compaction (A4): on vs off, both Phase 5 batched, EOS stopping, interleaved repeats

| n × G, S | off tok/s | on tok/s | speedup | decode slots off → on | wasted slots off → on |
|---|---|---|---|---|---|
| 4 × 4, 128 | 7.70 | 12.78 | **1.66×** | 2,048 → 892–1,043 | 1,085–1,234 → 38–122 |
| 8 × 4, 128 | 10.40 | 19.66 | **1.89×** | 4,096 → 1,686–1,883 | 2,376–2,563 → 104–185 |

Without compaction, more than half of all decode slots were spent on rows that had already finished.

**Machine noise:** absolute tok/s in `compact_bench` is lower than `rollout_bench` at the same configuration (7.7 vs 10.9). Free memory fell during the session because of other applications on the host, and the WSL VM was busy with a build. Ratios are taken within one interleaved run only.

## Combined estimate against Phase 4 (EOS workload, ratio of ratios)

Phase 4 → Phase 5 batched is 1.39× (4 × 4) and 2.31× (8 × 4). Compaction adds 1.66× and 1.89× in its own interleaved runs. The multiplied 2.3–4.4× is **not** a measurement, and per the Phase 5 rule ratios are not added or multiplied as evidence.

The combined pipeline is measured end to end in END_TO_END_COMPARISON.md.

## Verdict

| target | result |
|---|---|
| ≥ 2× over Phase 4 on representative generation | **GO for multi-group batches:** 2.1–2.6× without compaction. One group per batch is 1.1–1.6×. |
| competitive with optimized Transformers | cheapRL now *is* Transformers' own batched prefix reuse (`batch_repeat_interleave`) plus compaction. Phase 4 found that path faster than segkv in 5 of 8 configs. |
| no privileged length information | compaction uses only already-finished rows |
| segkv break-even | Phase 4 measured segkv faster than HF prefix reuse only at N = 32 (P = 512) and N = 8 (P = 2,048), with ≤ 4.5% process-memory saving at 0.5B. GRPO prompts here are 60–130 tokens with G ≤ 8, far below that point. **segkv removed** (431 lines with kv.py). The break-even is preserved as data, not as code. |

## Inside training (measured, END_TO_END_COMPARISON)

| workload | Phase 4 tok/s | Phase 5 tok/s | ratio |
|---|---|---|---|
| e2e, 1 prompt × G4 (median of 5) | 5.36 | 8.34 | 1.56× |
| e2e, 4 prompts × G4 (median of 3) | 8.61 | 12.58 | 1.46× |

Rollouts inside training are short and variable-length (EOS), so the 2× target is **met only in the multi-group, fixed-length micro-benchmark**, not end to end.
