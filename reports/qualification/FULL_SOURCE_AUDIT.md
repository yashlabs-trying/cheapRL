# Full source audit: `cheaprl/` at 20377fb

**Method:**
- A read-only pass over all 31 production modules (5,601 lines), with no code changes.
- Each module's import graph was checked against production code, tests and scripts.
- Risk-pattern scans covered broad excepts, subprocess calls, module state, unbounded containers, clones and path handling.
- Findings were confirmed by targeted reads, and some were exercised by `scripts/qualification/*`.

## Execution map: agent RL pipeline (`training/agent_rl.py` + `scripts/repair/agent_rl_run.py`)

| stage | code | input → output | time / memory | dtype / device | notes |
|---|---|---|---|---|---|
| Task | `benchmarks/agent_tasks.build_suite` | seed → `AgentTask` lists | O(tasks) | – | Deterministic (seed 1234). Repair tasks are multiple choice (see F-10). |
| Prompt | `agent_rl.episode_prompt` | task → token ids (P≈80–200) | 1 tokenizer call; repair adds 1 memoized test subprocess | int64 CPU | Chat template plus system prompt. |
| Rollout | `agent_rl.sample_group` → `segkv.SegmentedCache` | prompt → G responses + behavior log-probs | 1 prefill O(P²) plus G×S decode steps, each O(P+S); KV = P + G·S | fp32 CPU | Per-token Python loop with one model call per step (F-13); per-branch `torch.Generator`. |
| Reward | `agent_rl.Verifier` → `agent_tasks.verify` | (task, answer) → {ok} | 1 Python subprocess per unique answer (about 0.2–1 s) | – | Memoized on (task.id, answer); unbounded and not versioned (F-09). |
| Advantage | `grpo_hf.group_advantages` | rewards → A or None | O(G) | Python float | Population std, eps 1e-4; zero-variance groups → None. |
| Loss | `grpo_hf.packed_grpo_loss` (auto dense/tree) | GroupData → scalar | dense: O(T²) mask; tree: O(P² + G(PS+S²)); logits O(G·S·V) | fp32 | Full-vocabulary logits materialized (F-11). |
| Backprop | autograd | – | activations O(T·layers·hidden) plus logits | fp32 | One backward per group; accumulation verified exact. |
| Optimizer | AdamW on LoRA r8 (1.08M params) | – | about 13 MB state | fp32 | grad-clip 1.0. |
| Policy update | `LocalModel.bump_policy_version` | – | O(1) | – | Invalidates the prefix-KV key (`kv._key`). |
| Evaluation | `agent_rl.evaluate` | greedy over dev/test (repair: 4 rotations) | 57–66% of wall time | – | Dominant cost (F-14). |

## Findings

Severity scale: **CRITICAL** = wrong results or security breach. **HIGH** = can silently produce wrong or unsafe behavior. **MEDIUM** = latent defect or significant waste. **LOW** = quality issue.

| id | severity | file:line | finding | evidence |
|---|---|---|---|---|
| F-01 | HIGH (security) | `cheaprl/artifacts/cache.py:265-273` | `_restore_tar` writes to `cwd / m.name` without rejecting absolute paths or `..`. A poisoned or corrupted store entry that passes digest verification (for example one written by another process with store access) can write outside the workspace. | Read and confirmed. Stdlib `tarfile` `filter="data"` or an explicit check would close it. |
| F-02 | MEDIUM | `cheaprl/artifacts/cache.py:219-224` | If `_restore_tar` fails partway, partially restored files stay in `cwd`, then the build is re-executed on top of them. | Broad `except Exception` with no cleanup. |
| F-03 | MEDIUM | `cheaprl/artifacts/keys.py` (`build_dependency_set`), `benchmarks/runner.py` | The cache key includes only explicitly named env vars and probed tools. The benchmark engine passes no interpreter probe, so a Python upgrade at the same path reuses stale results, and an unnamed env var that changes behavior does not affect the key. | Read; reproduced in EXECUTION_CACHE_BENCHMARK adversarial tests. |
| F-04 | HIGH (dangerous default) | `cheaprl/benchmarks/real_training.py:191` | `train_grpo(..., lr=1e-3)` is still the default, the exact recipe that collapsed the policy (A×30 → D×30). The module still trains on multiple-choice letters. | Read. Remove the module or change the default (see verdict). |
| F-05 | MEDIUM | `cheaprl/training/tree_attention.py:84`, `grpo_hf.packed_grpo_loss` | The tree path raises `ValueError` unless the caller first calls `tree_attention.register()`. It fails loudly, not silently. Hit during this qualification. | `math_qual.py` first run. |
| F-06 | MEDIUM | `training/grpo.py`, `training/demo_rl.py`, `training/tiny_model.py`, `benchmarks/real_training.py` | Duplicate GRPO implementation (tiny-model path plus legacy real path) alongside `grpo_hf.py`. `demo_rl.py` has no importers. | Import graph. |
| F-07 | LOW | `cheaprl/scheduling/pipeline.py` (232 lines) | Not imported by any production module; only by tests and `scripts/run_ablations.py`. | Import graph. |
| F-08 | LOW | `cheaprl/trajectory/tree.py` (615 lines) | Used only by the benchmark "full" mode, where it measured neutral (2.68× vs 2.64×). The largest module, with no demonstrated value. | `results/repair/interleaved_repaired.json`. |
| F-09 | LOW | `cheaprl/training/agent_rl.py:52-78` | The verifier memo is unbounded and its key lacks a verifier or task-definition version. Safe within one process; unsafe if ever persisted. | Read. |
| F-10 | HIGH (evaluation validity) | `cheaprl/benchmarks/agent_tasks.py` (repair family) | Multiple-choice tasks invite letter-prior exploitation. Rotation mitigates it, but the family cannot measure code understanding at this scale; every trained model answers one letter. | `results/repair/rl_comparison.json`. Replaced by free-text sealed tasks (DATASET_INTEGRITY.md). |
| F-11 | MEDIUM (memory) | `cheaprl/training/grpo_hf.py:62-67` | `_token_logprobs` materializes full-vocabulary logits (T×151,936 fp32), plus a temperature copy and logsumexp buffers. This is the dominant activation memory at large scored-token counts (see ATTENTION_BENCHMARK crash analysis). | Measured. |
| F-12 | LOW (diagnostics) | `grpo_hf._objective`, `agent_rl_run.py` | No entropy, advantage distribution, EOS rate or ratio histogram. `kl_to_base` is reported as 0 when `kl_beta=0`, which reads as a measurement but is not one. | Read. |
| F-13 | MEDIUM (performance) | `agent_rl.sample_group`, `segkv.decode_branches`, `model.generate` | One Python-level model call per token, with `int()` per element in the inner loop. | See KV_CACHE_BENCHMARK. |
| F-14 | MEDIUM (performance) | `agent_rl.evaluate` | Greedy evaluation runs one episode at a time; the 4 repair rotations share a prompt prefix but are decoded separately. | 57–66% of RL wall time. |
| F-15 | LOW | `cheaprl/inference/kv.py:153` | `PrefixCache(budget_tokens=None)`, the default, is unbounded. | Read. |
| F-16 | LOW | `scripts/repair/agent_rl_run.py` | Imports inside the per-group loop; an ad-hoc path not in the library. | Read. |
| F-17 | INFO (security boundary) | `environments/base.py:141` (`FsEnv`) | A workspace clone with a filtered env, **not a sandbox**: no filesystem, network or resource isolation. Fine for the fixed task scripts it runs; must not execute model-generated code. Sealed tasks use the bwrap executor instead (SECURITY_AUDIT.md). | Read. |
| F-18 | MEDIUM (concurrency) | `artifacts/store.py:100`, `artifacts/cache.py:123,207,279` | One SQLite connection is shared across threads (`check_same_thread=False`). Only the INSERTs take `self._lock`; the SELECT lookups in `lookup`/`build`/`test` and the store's own reads run unlocked on that shared connection. Under 8 threads, 1�3 of 48 calls raised `sqlite3.InterfaceError` / `IndexError`. No wrong result was returned. | `cache_adversarial.py` concurrency test, reproduced in 2 of 2 runs. |
| F-19 | MEDIUM (correctness) | `artifacts/cache.py:296-307` (`test`), `:178-190` (`run`) | Timeouts (rc 124) and crashes are stored and reused. A transient timeout becomes a permanent cached failure for that key. | Test `timeout_result_cached`: `transient_timeout_reused=True`. |
| F-20 | MEDIUM (policy inconsistency) | `artifacts/cache.py:276-307` | `test()` takes no `op_class` and caches `Coverage.DECLARED` results **without** the `audited` gate that `cacheable()` enforces for `run()`. Callers can bypass the reuse policy. | Read. |
| F-21 | HIGH (correctness, by design) | `artifacts/keys.py` `DEFAULT_IGNORE`, `env_fingerprint` | False hits confirmed for: a dependency in an ignored dir (`.venv`, `node_modules`), an undeclared env var, and a dependency outside the workspace. Coverage is "full tree minus ignore list" plus declared env only. The independent cache avoids the first two (full env + no ignore list); both share the outside-tree limitation. | `cache_adversarial.json`. |

## Verified clean (no finding)

- **Policy-versioned prefix KV:** the key includes `policy_version`, bumped after every optimizer step.
- **Masking:** EOS, padding and loss masking are correct; see MATHEMATICAL_CORRECTNESS.
- **Packed paths:** no sibling leakage (exactly 0.0) and no stale-gradient accumulation (`opt.zero_grad(set_to_none=True)` every step).
- **Subprocess calls:** never `shell=True`; no `eval`, `exec` or `pickle` on untrusted data.
- **Cache integrity:** every cache read is digest-verified (`store.get(verify=True)`).

## Code that should be removed (no production use, or superseded)

`training/demo_rl.py`, the legacy GRPO path in `benchmarks/real_training.py` (F-04), and, pending owner decision, `scheduling/pipeline.py` and `trajectory/tree.py`. Together that is about 1,250 lines, 22% of `cheaprl/`. Nothing was removed during this audit (audit-first rule).
