# Feature survival ledger

Decision scale: KEEP / KEEP WITH RESTRICTIONS / SIMPLIFY / REMOVE / DEFER / BLOCKED. Every decision cites a measurement in `results/repair/`.

| feature | decision | evidence | restriction / note |
|---|---|---|---|
| GRPO objective (`grpo_hf._objective`): clipped surrogate, token-normalized, zero-variance groups dropped | **KEEP** | fp64 equivalence < 1e-11 (`tests/test_tree_attention.py`); real-model fp32 equivalence 3e-5 (`real_grad_equiv.json`) | — |
| Std-scaled group advantages, eps 1e-4 | **KEEP** | Matches TRL and verl defaults (RESEARCH_FINDINGS.md) | Returns None for zero-variance groups, so no NaN or ±∞. |
| Temperature-consistent behavior logprobs | **KEEP** | A1–A4 in RL_MATHEMATICAL_AUDIT.md; first-step ratio = 1 test | — |
| lr 1e-3 Adam recipe (frozen) | **REMOVE** | Causes the A×30 → D×30 letter collapse; KL 1.43 (`rl_collapse_diag.json`) | Default lr is 1e-4 for LoRA r8. |
| Label metric with silent "A" fallback | **REMOVE** | Inflated scores (constant A scores 9 on labels vs 7 verified) | Success now means verified execution. |
| Multiple-choice evaluation without rotation | **REMOVE** | Fake gains of 12→20 and 12→25/64 were letter-prior shifts (seed 1: "A" on 32/32 repair tasks) | Replaced by 4-rotation, position-invariant scoring. |
| Option rotation during training | **KEEP** | Removes the systematic letter reward; regression test | Does not stop random letter-prior drift (v2 GRPO s0: B → D). |
| Dynamic sampling | **KEEP WITH RESTRICTIONS** | `v2_grpo_dyn_s0.json` (see RL_RECIPE_EXPERIMENTS.md) | Only at an equal sampled-token budget. |
| Shaped reward, KL penalty, LR sweep beyond 1e-4 / 3e-5 | **DEFER** | Not run in the corrected protocol, for time | The binary verified reward is the default. |
| Persistent shared-prefix KV (`segkv.SegmentedCache`) | **KEEP WITH RESTRICTIONS** | 70–96% physical KV reduction; greedy-identical in 36/36 configs (`kv_persistent.json`) | Branches decode in lockstep. Use for group sampling with N ≥ 8; decode is 0.65–1.65× vs HF batched. |
| Dense packed shared-prefix training | **KEEP (default)** | Faster than tree in 10/11 CPU configs (`tree_attention_rows.jsonl`) | Only while the fp32 mask is ≤ 256 MB (`choose_mode`). |
| Tree (segmented) training attention | **KEEP WITH RESTRICTIONS** | Exact; no T² mask; 2–7× fewer attention pairs | Auto-selected only above the mask budget; no CPU wall-time gain measured. |
| FlexAttention / compiled block-sparse kernels | **BLOCKED** | No C++ compiler; no GPU | GPU experiment specified in TREE_ATTENTION_RESULTS.md. |
| Prefix-affinity scheduler | **REMOVE** | Simulator FCFS = affinity in all regimes; real model: affinity worse than grouped (20.5 s vs 17.1 s) (`scheduler_qual.json`) | Batched decode kept in `inference/batching.py`. |
| Reuse cache with repaired engine (one execution per miss, no build step, non-durable digest-verified store) | **KEEP** | 2.64× vs independent; 98/100 wins; 100/100 correct; 0 invalid reuse (`interleaved_repaired.json`) | — |
| Frozen cache engine path (double execution) | **SIMPLIFY (delete later)** | 1.14×, with losses on 40/100 tasks | Kept only behind `repaired=False` as the comparison baseline. |
| Cost-aware cache admission | **REMOVE** | 0 bypasses in 100 tasks | Deleted from the code. |
| Durable (fsync) store for cache results | **KEEP WITH RESTRICTIONS** | 28–33 ms per put | Only for non-reproducible artifacts; cache results use `durable=False`. |
| Persistent warm check workers | **REMOVE (rejected)** | No fork on Windows; state-reset risk | — |
| Incremental hashing | **DEFER** | Under 2% of per-call cost | — |
| KV policy-version key | **KEEP** | Regression test: a stale adapter cannot hit | — |
| Trajectory-tree accounting on top of the cache | **KEEP** | 2.68× vs 2.64× (neutral); no correctness cost | No measurable speed value on its own. |
