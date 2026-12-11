# Failure Analysis

Every item below was observed during development. Failed experiments are kept, not deleted.

## 1. Correctness bugs found and repaired

### F1. Cache key included the absolute workspace path → no cross-branch reuse

* **Symptom:** duplicate branches never hit the test cache; hit rate 0%.
* **Cause:** `DependencySet.cwd` was the absolute temp directory, so identical content in different branch directories produced different keys.
* **Repair:** added audited `normalize_cwd`; the tree hash is still computed from the real path, but the key uses `<workspace>` only when the caller asserts path independence (`audited_path_independence=True`). Without the audit, the path remains in the key.
* **Regression test:** `test_audited_normalization` semantics covered by the cache tests; a path-printing command is not normalized.
* **Residual risk:** a path-sensitive command that is mistakenly audited would return stale output. This is a user contract, documented.

### F2. Normalized cwd was used as the directory to hash

* **Symptom:** after adding normalization, all branches produced the same tree hash (empty directory `<workspace>`), so a broken candidate hit the passing candidate’s cache.
* **Repair:** hash the real `cwd`, store the normalized string only in the key.
* **Regression test:** `test_test_cache_conservative_and_declared`, benchmark `broken` branch must fail in every mode.

### F3. Node id included mutable invalidation metadata

* **Symptom:** `verify()` reported structural errors after `invalidate`.
* **Cause:** `reason` was part of the content-derived id, but invalidation changed it.
* **Repair:** id covers content, not lifecycle metadata (`valid`, `reason`).
* **Regression test:** `test_tree_snapshot_restore_and_invalidation`.

### F4. Snapshot mutated an existing node’s artifacts

* **Symptom:** node id no longer re-derived after `snapshot()`.
* **Repair:** `Snapshot` owns its reference; nodes are never mutated. Added `release_snapshot`.
* **Regression test:** `test_tree_snapshot_restore_and_invalidation`.

### F5. Cache returned corrupted artifacts as valid

* **Symptom (adversarial):** overwriting a cached stdout blob could feed poison to a caller.
* **Repair:** all reuse reads verify the content digest; corruption becomes a miss and increments `integrity_rejections`.
* **Regression tests:** `test_corrupted_tool_result_is_a_miss_not_poison`, `test_corrupted_test_result_is_a_miss`.

### F6. First response token was dropped from the training objective

* **Symptom:** packed and independent paths agreed with each other but both skipped the token predicted by the last prompt position.
* **Repair:** explicit boundary term scored from the shared last-prefix logits; independent reference supervises the same position. This is now the design in `tree_pack.py`.
* **Regression test:** the loss/gradient comparison would fail; real-model logits check covers positions.

### F7. Packed GRPO batch was fed to a TinyGPT-only function with a real HF model

* **Symptom:** real training crashed on `attn_bias=`/`positions=`.
* **Repair:** added `packed_grpo_loss_hf` using `attention_mask`/`position_ids`; real run completed.
* **Regression:** real run executes; 30-task evaluation completes.

### F8. Pipeline closed downstream queues before producers finished

* **Symptom:** `PipelineError: queue closed`, lost items.
* **Repair:** close stage *k+1* only after all stage-*k* workers join; cancellation is handled without unhandled thread exceptions.
* **Regression tests:** `test_pipeline_runs_all_items_in_order_agnostic`, `test_cancellation_stops_workers`.

### F9. Unsafe tar extraction

* **Symptom:** a snapshot containing `../outside.txt` could escape the destination.
* **Repair:** resolve each member and require it to stay under the destination.
* **Regression test:** `test_unsafe_snapshot_paths_are_rejected`.

### F10. Experiment cache conflated measured and simulated results

* **Symptom:** a simulated record could dedupe a measured one.
* **Repair:** the key includes `source`; separate lookups.
* **Regression test:** `test_experiment_cache_separates_measured_and_simulated`.

## 2. Negative or inconclusive results (kept)

### N1. Real-model GRPO made held-out performance worse

* Before: 10/30 (33.3%). After 2 steps: 4/30 (13.3%); greedy choice moved from all-A to all-D.
* Only 1 of 8 groups had reward variance per step; 32 short trajectories and lr 1e-3 are not a viable training recipe.
* **Verdict:** training path qualified (finite gradients, real update, logged logprobs verified to 7.8e-8), but **no policy improvement claim**. Needs more data, lower LR, KL or entropy regularization, and more steps.

### N2. 68% of tiny-model GRPO steps were skipped

* 136/200 steps had zero reward variance. Learning still occurred (33.3% → 58.3% token accuracy), but most rollouts produced no gradient.
* **Verdict:** sample efficiency on sparse rewards is a first-order bottleneck. Curriculum or denser reward is needed.

### N3. Prefix-affinity scheduling showed no benefit

* Simulator: identical makespan (2.007 s), identical hit tokens (5681), identical p50/p95 waits to FCFS in the shared-prefix workload.
* **Verdict:** do not claim a scheduling win. The simulator’s cache hits are already maximal; ordering only matters when cache capacity causes eviction, which this workload did not trigger.

### N4. Caching loses on cheap tasks

* Cheapest third: env 0.942×, tests 0.944×, cache 0.907×, full 0.946× vs independent.
* **Verdict:** reuse must be gated by expected saved work. A production engine should estimate task cost and bypass caching below a threshold.

### N5. KV sharing is transient with the HF cache

* At fork: shared tensors (unique bytes do not double).
* After one append: HF concatenates, so 8 branches use 44.6 MB instead of 5.3 MB.
* **Verdict:** prefill compute reuse is real; sustained memory sharing needs a chunked/custom attention backend. We do not claim 50% KV memory reduction for the Python path. MemoryEnv and workspace snapshots do meet their memory goals.

### N6. Full-suite mode ordering biased the first benchmark

* Independent ran first (cold), full last (warm); `cache` appeared slower than `full`.
* **Verdict:** replaced the claim with the interleaved 40-task comparison (mode order rotated). Raw totals are still reported, clearly marked as order-confounded.

### N7. Real-model fp32 packing is not bit-exact

* 8-branch packed vs independent: `8.58e-5` max logit difference; 2-branch probe was 0.0.
* **Verdict:** reduction-order noise. Tolerance `2e-4` is stated; the fp64 oracle is exact to `2e-14`.

### N8. Filesystem backend is slow on Windows

* Snapshot 33 ms, restore/clone ~143 ms for 40 tiny files. This is why `env` alone is only 1.05× and loses on cheap tasks.
* **Verdict:** CONDITIONAL GO; it needs a Linux/overlay or hardlink-aware backend for heavy workspaces, and the hardlink path is guarded because in-place external writes would corrupt siblings.

### N9. ForkRL could not be executed

* No Linux root, no tfork kernel modules, no btrfs podman store, no GPU/vLLM host.
* **Verdict:** BLOCKED. We audited the code and papers; we did not fabricate a comparison.

## 3. Adversarial coverage summary

| Attack | Result |
|---|---|
| Cache collision by editing a source file | miss, correct re-run |
| Env var change that affects behavior | miss |
| Nondeterministic command | never stored |
| Mutating command | never stored |
| Corrupted tool/test blob | miss + re-execution |
| Crash-partial blob | invisible |
| Stale KV for a different model revision | different key (model+revision in key) |
| Cross-branch FS contamination (API writes) | impossible; branch isolated |
| Hardlinked in-place mutation | `run()` refuses before execution |
| Unsafe snapshot path | rejected |
| Stale policy samples in GRPO | rejected |
| Memory/artifact budget overflow | live data never evicted; raises instead |
| Snapshot restore of a released node | digest refcounted; remains readable until released |

Zero invalid cache reuse and zero cross-branch contamination were observed in tests and in all 100-task benchmark runs. These are test results, not a proof of universal safety.
