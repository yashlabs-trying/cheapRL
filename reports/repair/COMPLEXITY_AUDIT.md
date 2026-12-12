# Complexity audit vs frozen 90fd51a

Commands:
- `git diff --stat 90fd51a -- cheaprl tests`
- Line counts via `git show 90fd51a:<file> | wc -l` and `wc -l`.

## Totals

| | 90fd51a | repair branch | change |
|---|---|---|---|
| `cheaprl/` Python files | 26 | 31 | +6 new, −1 deleted |
| `cheaprl/` Python lines | 4,629 | 5,601 | +972 (+21%) |
| `tests/` Python lines | 904 | 1,158 | +254 |
| Evidence scripts (`scripts/repair/`) | – | 1,390 | experiment harness only, not imported by `cheaprl` |

## Modified existing modules (+82 / −197, net −115 lines)

| file | +/− | why |
|---|---|---|
| `inference/scheduler.py` | **−160 (deleted)** | Prefix-affinity scheduler was neutral or worse (SCHEDULER_QUALIFICATION.md). |
| `inference/model.py` | +12/−2 | Logprobs at the sampling temperature; EOS kept by default; `policy_version`. |
| `inference/kv.py` | +3 | Policy version in the KV key, so a stale adapter cannot hit. |
| `training/tree_pack.py` | +11/−8 | `build_mask=False`: no O(T²) mask for the tree path. |
| `benchmarks/real_training.py` | +10/−8 | No silent "A" label fallback; success means verified execution; temperature-consistent logprobs. |
| `benchmarks/runner.py` | +30/−16 | `repaired=True`: one execution per miss, no redundant build, non-durable store. |
| `artifacts/store.py` | +9/−3 | `durable=False` option (no fsync); reads still digest-verified. |
| `artifacts/cache.py` | +7 | Bookkeeping-time stat. Cost-aware admission was built, measured (0 bypasses in 100 tasks) and **removed**. |

## New modules (+1,087 lines)

| file | lines | role | could it be smaller? |
|---|---|---|---|
| `inference/segkv.py` | 183 | Persistent shared-prefix KV (segmented cache + exact attention). | Smallest form that keeps HF's model code unmodified. |
| `training/tree_attention.py` | 104 | Exact mask-free shared-prefix training attention. | Reuses `segmented_attention`; used only above the mask budget. |
| `training/grpo_hf.py` | 163 | One GRPO objective with three numerically equivalent paths (independent / dense / tree) plus `choose_mode`. | No. |
| `training/agent_rl.py` | 258 | Sampling, verifier memo, rotation-invariant eval, recipe config. | The recipe config could shrink once the recipe is fixed. |
| `benchmarks/agent_tasks.py` | 313 | Executable, split-disjoint learning tasks. | Evaluation data, not runtime. |
| `inference/batching.py` | 66 | Batched decode kept from the deleted scheduler module. | Moved, not new. |

## Features removed or not added

- **Removed:**
  - The prefix-affinity scheduler (−160 lines plus one test).
  - Cost-aware cache admission (built, measured, deleted).
- **Not added:**
  - Persistent warm workers (unsafe on Windows, unneeded after the repairs).
  - Incremental hashing (under 2% of cost).
  - FlexAttention or compiled kernels (BLOCKED, and unneeded on CPU).
  - Any paged-KV system. HF's `PagedAttentionCache` was evaluated and rejected because it copies KV every step.

## Assessment

- **Runtime code:** the repair adds about 21% to `cheaprl`. Most of it is two exact attention paths (segmented KV and tree training) and the honest RL harness.
- **Optional paths:**
  - The tree training path is used only when the dense mask would exceed 256 MB.
  - Segmented KV is opt-in for group sampling.
- **Defaults:** the cache repairs are a `repaired=True` switch on the benchmark engine. The frozen behavior is kept as a reference for comparison.
- **Simplification candidate:** once the repaired engine is adopted as the default, the `repaired` flag and the frozen double-execution path can be deleted.
