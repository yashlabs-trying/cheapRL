# RL Mathematical Audit

Scope: the path `Task → prompt → behavior policy → sampling → token ids → environment → reward → advantage → old/new logprobs → clipped objective → backward → optimizer → evaluation`. It covers `cheaprl/training/{grpo.py, tree_pack.py, lora.py}`, `cheaprl/benchmarks/real_training.py`, `cheaprl/inference/model.py`, and the new `cheaprl/training/{grpo_hf.py, tree_attention.py, agent_rl.py}`.

The independent references are DeepSeekMath GRPO (arXiv 2402.03300), DAPO (2503.14476), Dr. GRPO (2503.20783), TRL `GRPOTrainer`/`GRPOConfig` (main branch, read via a subagent), and verl `core_algos.py`.

## Findings in the frozen code (`90fd51a`)

| # | Item | Status at 90fd51a | Severity | Repair |
|---|---|---|---|---|
| A1 | First response token predicted by the last prompt position | correct (boundary term) | — | kept |
| A2 | Token alignment of the body (`logp[s:e-1]` predicts `ids[s+1:e]`) | correct | — | kept; re-verified in fp64 |
| A3 | Position ids restart at P for each packed branch | correct | — | kept |
| A4 | Loss sign (`-surrogate`), clip direction (`min(rA, clip(r)A)`) | correct | — | kept, regression tests added |
| A5 | Advantage `(r-μ)/(σ+1e-4)`, population σ, zero-variance groups skipped | correct; matches TRL `scale_rewards="group"` (1e-4) | — | kept; `scale_by_std=False` (Dr. GRPO) added for ablation |
| A6 | Token normalization: per-group token count, then **summed** over groups | a valid choice, but the effective lr scales with the number of informative groups | low | new path normalizes by all tokens in the batch (DAPO/TRL `dapo` default) |
| A7 | **Behavior logprobs logged at T=1 while sampling at T=0.9** | π_old ≠ sampling distribution, so the estimator is biased (first-step ratio still 1) | medium | logprobs now use `logits / T` on both sides (as TRL does); `model.generate` logs the behavior distribution |
| A8 | **No EOS stop; post-EOS tokens trained** | defect, but not causal for the collapse (see root cause) | low | generation stops at EOS (EOS kept and trained, as in TRL's completion mask) |
| A9 | top-p truncation not reflected in logged logprobs | latent (default top_p=1) | low | top-p is not used by the repaired path |
| A10 | Reference model / KL | none (TRL default `beta=0`) | — | optional k3 KL to the **base model by disabling LoRA** (no weight copy) |
| A11 | Optimizer step size relative to signal (AdamW 1e-3, 1 informative group) | **cause of collapse** | high | see recipe experiments |
| A12 | Evaluation label fallback `"A"` when no option is valid | **defect**: rewarded position bias | high | success is verified execution only |
| A13 | Packed HF path builds a dense (T,T) float mask | correct but O(T²) | perf | segmented tree attention (`tree_attention.py`) |
| A14 | Prefix-KV cache key lacks weight/adapter version | **defect**: stale KV after an optimizer step would hit | high (latent) | `policy_version` in the key, bumped after each update; regression test |
| A15 | Policy-version check for groups (`validate_group`) | correct | — | kept |
| A16 | LoRA: base frozen, A kaiming, B zero (policy unchanged at init), only A/B trainable | correct; gradients reach only A/B (B first, since B=0) | — | kept; targets widened to q,k,v,o in the repaired recipe |
| A17 | Multiple optimizer steps on the same rollouts (μ=2) | valid PPO epochs; at lr 1e-3 the 2nd step ratios reached 4.5 | medium | repaired recipe uses μ=1 (TRL default `num_iterations=1`) |

## Independent mathematical reference

For each response token, with behavior policy β (sampling temperature T) and current policy π_θ at the same T:

```
r_t = π_θ(y_t | x, y_<t) / β(y_t | x, y_<t)
J   = Σ_g Σ_i Σ_t m_{i,t} · min(r_t A_i, clip(r_t, 1-ε_lo, 1+ε_hi) A_i) / Σ m
∇J at θ = θ_old (r=1) = Σ m A_i ∇ log π_θ(y_t) / Σ m        (REINFORCE with group baseline)
```

Tests that pin this down (`tests/test_repair_regressions.py`):
* the first step has ratio exactly 1, nothing is clipped, and a positive advantage gives a gradient that raises log π;
* an extreme advantage whose ratio is outside the clip range produces zero gradient;
* masked (observation) tokens contribute exactly zero gradient;
* zero-variance groups produce no advantage.

The equivalence of the three execution paths (independent / dense packed / segmented tree) for loss and **every parameter gradient** is in `REAL_MODEL_GRADIENT_EQUIVALENCE.md`.

## Normalization choices (research matrix excerpt)

| Mechanism | Source | Adopted? | Why |
|---|---|---|---|
| Group std scaling | GRPO, TRL default | ablated (`scale_by_std`) | Dr. GRPO shows a difficulty bias; with binary rewards and G=8 the effect is a per-group rescale |
| Per-sequence 1/|o| | GRPO | no | Dr. GRPO length bias; our responses are short |
| Token-level batch mean | DAPO, TRL default `dapo`, verl `token-mean` | yes | stable effective lr regardless of informative-group count |
| Clip-higher ε_hi | DAPO | available, not needed (see recipe) | entropy did not collapse at small lr |
| Dynamic sampling | DAPO | tested at equal token budget | see `RL_RECIPE_EXPERIMENTS.md` |
| KL to reference | GRPO (β>0), TRL default β=0 | available (LoRA-off reference) | tested once |
| Behavior/trainer logprob mismatch correction | TRL `vllm_importance_sampling_correction`, verl recomputation | not needed | the same fp32 model samples and trains; logged logprobs verified against recomputation |
