# Real-model gradient equivalence

Raw data: `results/repair/real_grad_equiv.json`
Reproduce: `python scripts/repair/real_grad_equiv.py`

## Setup

- **Model:** Qwen/Qwen2.5-0.5B-Instruct, fp32, on CPU (i5-1155G7, 4 threads).
- **Adapter:** LoRA rank 8 on the q, k, v and o projections, 1,081,344 trainable parameters.
- **Groups:** 3 real GRPO groups sampled from the agent task suite: deps, config and repair. Each has G=8.
  - Prompt lengths are 95, 76 and 139 tokens.
  - Response lengths are 2–14 tokens; these vary within a group, so padding and masking are exercised.
  - Advantages are real group-normalized values, including one skewed repair group (one success, +2.64 vs −0.38).
- **Reference:** the independent path, one forward pass per (prompt, response) sequence with ordinary causal SDPA.
- **Candidates:**
  - **dense:** packed shared prefix with a dense O(T²) additive mask, the frozen 90fd51a method.
  - **tree:** packed shared prefix with segmented attention and no mask (`cheaprl/training/tree_attention.py`).
- **Comparison:** all three use the same `_objective` (clipped surrogate, token-normalized). After the gradient comparison, one Adam step (lr 1e-4) is applied from identical states and the updated models are compared.

## Results

| path | loss \|Δ\| | grad rel L2 | grad max \|Δ\| | Adam m max \|Δ\| | param update max \|Δ\| | post-update logit max \|Δ\| | greedy equal (6 prompts) | fwd+bwd s |
|---|---|---|---|---|---|---|---|---|
| independent (ref) | — | — | — | — | — | — | — | 76.1 |
| dense packed | 3.6e-7 | 3.3e-5 | 1.0e-5 | 1.0e-6 | 1.9e-4 | 1.3e-4 | 6/6 | 15.0 |
| tree packed | 3.6e-7 | 3.4e-5 | 1.5e-5 | 1.5e-6 | 1.9e-4 | 1.0e-4 | 6/6 | 21.6 |

The reference gradient norm is 3.68.

## Interpretation

- **fp32 agreement:** both packed paths agree with the independent reference to about 3e-5 relative L2 in fp32. This is the size expected from fp32 summation-order differences over 24 layers. The reference itself is unbatched, so it differs only in reduction order.
- **Exactness:** fp64 tests show the algorithm is exact, so these fp32 differences are not algorithmic. `tests/test_tree_attention.py` runs a tiny Qwen2 in fp64 with an fp64 RMSNorm; there, loss and all gradients agree with the independent reference to < 1e-11 over four layouts, including ragged branches, 1-token prefixes, active clipping and a sibling-leakage probe.
- **The parameter-update difference (1.9e-4 ≈ 2·lr) is Adam, not a gradient error.**
  - Adam's first step is approximately lr·sign(g).
  - For coordinates where g is near zero, a 1e-6 difference can flip the sign, which moves that coordinate by 2·lr.
  - The first-moment difference (1e-6) and the post-update logits (≤1.3e-4, all greedy tokens identical) show the policies stay equivalent.
- **Speed on this CPU:**
  - Both packed paths are 3.5–5× faster than the independent reference because the shared prefix is computed once.
  - Tree is slower than dense here (21.6 s vs 15.0 s). At these sequence lengths (packed T ≈ 170–200) the dense mask is small, and SDPA's fused path beats the Python-level segmented merge.
  - See TREE_ATTENTION_RESULTS.md for where the crossover lies.

## Verdict

- **Correctness:** the repaired packed training paths produce the same GRPO objective and gradient as independent per-sequence training on the real model, within fp32 precision.
- **Speed:** no GPU timing claims are made; all timings are CPU-only.
