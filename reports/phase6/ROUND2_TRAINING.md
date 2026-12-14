# Round 2 training: SFT warm start + cheapRL GRPO → cheapRL-Qwen-Engineer-V2

All runs: Qwen2.5-Coder-0.5B-Instruct @ `ea3f2471…`, fp32, 4 CPU threads, LoRA r8 on q/k/v/o, train split only, one seed (seed 0). **Every finding here is single-seed and preliminary.** Training reward is **not** used as evidence of learning; dev, diag and blind evaluations are.

## Runs

| Run | Start | Stage | Steps | Optimizer updates | Useful groups | Generated tokens | Wall (h) |
|---|---|---|---|---|---|---|---|
| SFT-only | base | SFT, 2 epochs × 300 verified demos | 150 opt. steps | 150 | n/a | 0 (teacher-forced) | 1.68 |
| **V2** | SFT | GRPO + dynamic sampling | 25 | 24 | **62** | 70,517 | 2.56 |
| V2-ordinary | SFT | GRPO, no dynamic sampling | 25 | 22 | 41 | 32,437 | 0.99 |
| V1 (Round 1) | base | GRPO | 55 | 11 | 13 | 141,556 | 4.19 |
| V1-continued | V1 @ 55 | GRPO | +25 (→ 80) | +4 | +4 | 68,019 | 1.59 |

Totals per frozen model, counting compute from base:

| Model | Total wall time | Composition |
|---|---|---|
| SFT-only | 1.68 h | SFT only |
| V2 | **4.24 h** | 1.68 SFT + 2.56 GRPO |
| V2-ordinary | 2.67 h | 1.68 SFT + 0.99 GRPO |
| V1 | 4.19 h | GRPO only |
| V1-continued | **5.78 h** | GRPO only |

## Training dynamics

| | V1 (1–55) | V1-cont (56–80) | V2 | V2-ordinary |
|---|---|---|---|---|
| Completions that succeeded (final draw) | 14/880 | 5/400 | 108/400 (biased, see note) | 91/400 |
| Useful groups per hour | 3.1 | 2.5 | 24.2 | **41.6** |
| Useful groups per 10k generated tokens | 0.92 | 0.59 | 8.79 | **12.64** |
| Mean rollout rounds per step | 1 | 1 | 2.88 (max 3) | 1 |
| Trained tokens | 7,021 | 2,842 | 17,662 | 12,690 |
| EOS rate (stopped before max_new) | 0.82 | 0.78 | 0.99 | 0.99 |
| Entropy, first 5 → last 5 steps | 0.63 → 0.77 | 0.60 → 0.68 | **0.24 → 0.10** | **0.22 → 0.08** |
| Max KL to base (monitor) | 3e-4 | ~0 | 0.87 | 0.81 |
| Max grad norm (clipped at 1.0) | 1.38 | 1.08 | 4.54 | 6.50 |
| Nonfinite values | none | none | none | none |
| Peak RSS / lowest free RAM | 2,453 / 1,344 MB | 2,503 / 2,217 MB | 2,146 / 1,240 MB | 2,420 / 1,447 MB |

**Note on bias.** V2's training success rate is pushed towards 0.5, because dynamic sampling replaces uniform groups. Do not compare it with V2-ordinary's rate.

**Note on KL.** KL to base for V2 and V2-ordinary is mostly the SFT shift: their reference is the base model, not the SFT model.

## Reading

**1. SFT removed the reward-sparsity bottleneck (F2).**
- Starting GRPO from SFT, 41–62% of groups carried a gradient (V2-ordinary 41/100, V2 62/100 over 25 steps). V1 managed 6%.
- On the same prompts in the same order, V1 made 3 updates in its first 25 steps; V2 made 24.

**2. Dynamic sampling bought more useful groups per *step* at a higher cost per *unit of compute*.**
- Per step: 62 vs 41 useful groups (+51%).
- Per hour: 24.2 vs 41.6 (−42%). Per 10k generated tokens: 8.8 vs 12.6 (−30%).
- On a CPU, where generation is 76–95% of step time, redrawing groups costs more than it returns at this success rate.
- This is the opposite of DAPO's GPU-scale result. As the spec warned, a technique that works at scale does not automatically transfer to this setting.

**3. RL on top of SFT sharpened the policy.** Entropy fell to about 0.1, against 0.2 after SFT and 0.6–0.7 for base/V1. This was expected after imitation, and it risks hurting pass@k, which is measured on blind (FINAL_BLIND_BENCHMARK.md).

**4. More RL on the base-started policy did nothing.** V1-continued spent 1.59 h more for 4 updates. Its dev outputs equal V1's.

**5. Numerical safety.**
- Grad norms before clipping reached 4.5–6.5 in the SFT-started runs, and clipping to 1.0 bounded every update.
- No nonfinite rewards, losses or gradients occurred.
- No run hit the RAM floor. The lowest point was 1,240 MB in V2, 40 MB above the guard.

## Checkpoint selection (dev only, fixed in advance)

| Dev pass@1 (30 tasks) | Value |
|---|---|
| V2 step 10 / 20 / 25 | 2 / 2 / 2 (A6_edge_cases-03/04, the same 2 tasks as SFT-only) |
| V2-ordinary step 25 | 3 (adds A6_edge_cases-02) |
| V1-continued step 80 | 2 (B6_revert-01/02, the same as base and V1) |
| SFT-only | 2 |
| base | 2 |

- **Tie-break:** the latest checkpoint. **V2 = `results/phase6/train/v2/adapter_step025.pt`.**
- V2-ordinary's 3/30 is a control result. It was **not** used to re-pick V2, because the V2 definition (dynamic sampling) was registered before training.
- Dev cannot separate these models: 2 vs 3 tasks out of 30 is within noise.

**Dev failure classes** (`audit.py`):

| Model | F1 | F6 | F5 | F4 | F9 |
|---|---|---|---|---|---|
| V2 | 18 | 9 | 1 | 0 | 0 |
| V2-ordinary | 18 | 8 | 1 | 0 | 0 |
| V1-continued | 9 | 4 | 7 | 5 | 3 |

- The SFT-started models have **no format (F4) or repetition (F9) failures left**. Their failures are now wrong solutions (F1) and wrong commands (F6).
- Example: `git commit` without `git add` in B6_revert and F6_export_csv_commit.

## Files

`results/phase6/train/{sft,v2,v2ord,v1}/`:
- `log.jsonl`
- `samples.jsonl` (GRPO runs)
- `args.json`
- the kept adapters (`sft/adapter_final.pt`, `v2/adapter_step025.pt`, `v2ord/adapter_step025.pt`, `v1/adapter_step055.pt`, `v1/adapter_step080.pt`)

Budget accounting is produced by `scripts/phase6/trainstats.py`.
