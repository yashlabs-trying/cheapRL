# veRL architecture audit

- **Version:** `volcengine/verl` at `bb7ae42ac4a935d43973ac60b1470db97e08dc49` (2026-12-11), shallow clone in `competitors/verl`.
- **Not installed:** veRL's runtime requires Ray, FSDP/Megatron and GPU workers.
- **GPU training: UNTESTED.** No GPU is available, and rented GPUs are forbidden.
- **CPU math: PARTIAL.** veRL's upstream `compute_grpo_outcome_advantage` was extracted verbatim from source by AST, with no reimplementation, and executed against cheapRL. Raw data: `results/qualification/verl_math.json`.

## Measured: GRPO advantage

| reward group | veRL / cheapRL advantage ratio | Bessel √((n−1)/n) |
|---|---|---|
| [1,0,0,1] | 0.866197 | 0.866025 |
| [1,0×7] | 0.935695 | 0.935414 |
| 6 graded rewards | 0.913192 | 0.912871 |
| [1e6, −1e6, 3, 0] | 0.866025 | 0.866025 |
| [1,1,1,1] (zero variance) | veRL: advantages 0 (kept); cheapRL: group dropped | – |

veRL uses `torch.std` (Bessel-corrected) with eps 1e-6; cheapRL uses population std with eps 1e-4. The residual differences, at most 3e-4, are exactly the eps term. This is the same definitional split found with TRL: the same algorithm family with a different normalization constant, not a defect.

## Architecture (source reading)

| aspect | veRL | cheapRL |
|---|---|---|
| Control | Ray single-controller; separate actor, rollout, ref and critic worker groups; "hybrid engine" colocates training and rollout weights on GPUs. | Single process, single CPU. |
| Rollout | vLLM or SGLang engines (paged KV, prefix caching, continuous batching). | HF model plus a custom `SegmentedCache` (shared prefix stored once), one Python step per token. |
| Training backend | FSDP / FSDP2 / Megatron / TorchTitan; `use_remove_padding` (packed varlen flash-attention); `use_dynamic_bsz` (token-budget micro-batches). | Packed shared-prefix sequence with a dense additive mask or segmented attention; one group per forward. |
| Advantage estimators | GAE, GRPO (plus vectorized), GDPO, pass@k-GRPO, RLOO, REINFORCE++, ReMax, OPO, GPG, optimal token baseline, … (registry). | Group-relative only. |
| Policy loss | Registry. Default `vanilla` = PPO clip + **dual-clip** (`clip_ratio_c=3`, caps the loss for negative advantages at large ratios) + log-ratio clamp ±20; optional rollout importance-sampling correction weights. | PPO clip with asymmetric `clip_high`; no dual clip; no log-ratio clamp. |
| Loss aggregation | `token-mean` (default; global token count across data-parallel ranks), `token-sum`, `seq-mean-token-sum(-norm)`, `seq-mean-token-mean`. | Global token mean only. |
| KL | Reward-side KL controller (fixed or adaptive) and/or loss-side KL (`low_var_kl` = k3 and others). | Loss-side k3 only. |
| Scale | Multi-node, tensor/pipeline/sequence parallel. | One CPU. |

## What cheapRL should take from veRL

1. **Dual-clip and a log-ratio clamp.** Both are cheap and stabilize negative-advantage tokens with exploding ratios. Clipping is already shown active and exact in cheapRL's math tests, but the unbounded negative side is a known PPO failure mode.
2. **Loss-aggregation choice made explicit,** for example a `seq-mean-token-sum-norm` option, so that the length bias of token-mean is a decision rather than an accident.
3. **Remove-padding packing** is the same idea as cheapRL's packing, generalized to unrelated sequences. cheapRL's packed path handles only one shared prefix per forward; packing several groups per forward would cut per-call overhead (see ATTENTION_BENCHMARK).

## What cheapRL should not copy

The Ray, worker-group and hybrid-engine machinery solves multi-GPU orchestration that a single-CPU project does not have.
