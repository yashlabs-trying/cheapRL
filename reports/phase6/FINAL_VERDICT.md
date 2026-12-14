# Final verdict: Phase 6, small-model intelligence, RL and frontier challenge

**Scope.**
- Qwen2.5-Coder-0.5B-Instruct, trained on one laptop CPU (no GPU, no paid API).
- Track A one-shot executable engineering tasks.
- Final 60-task blind benchmark, evaluated once after freezing.
- Single seed per training condition: **every finding is preliminary.**
- DeepSeek was **BLOCKED** throughout (no authorized endpoint or key).

**Labels.**

| Label | Meaning |
|---|---|
| GO | Supported by blind evidence that survives correction |
| CONDITIONAL GO | Supported, with a stated restriction |
| NO GO | Tested and not supported, or contradicted |
| BLOCKED | Could not be tested for an external reason |
| UNTESTED | Not attempted |

## Headline

| Model | Blind pass@1 |
|---|---|
| Base | 2/60 |
| V1 (Round 1 GRPO) | 2/60 |
| **SFT on 300 verified train references** | **17/60** |
| V2 (SFT + GRPO with dynamic sampling) | 10/60 |
| V2-ordinary | 11/60 |

- **All measured improvement came from the supervised warm start.**
- RL from base did nothing measurable on blind.
- RL after SFT *reduced* blind success: 7 tasks lost, 0 gained, p = 0.016 raw / 0.094 Holm.

## The 19 questions

**1. How capable was base Qwen before training?** — *Measured.*
- Pass@1: diag 6/60, dev 2/30, **blind 2/60** (Wilson 0.009–0.114).
- Every success was an L1 task. Zero on git, SQLite, dependency and workflow tasks.
- Dominant failures: environment misreading (F5), repetition until the token limit (F9), wrong edits (F1).

**2. How capable was DeepSeek on the same tasks?** — **BLOCKED.**
- No authorized endpoint or key was available (DEEPSEEK_API_KEY was unset at process, user and machine level, and there was no prior configuration).
- Nothing was sent and nothing is estimated.

**3. Did Round 1 reinforcement learning produce measurable improvement?** — **NO GO.**
- Diag: 11 vs 6, all 5 wins on one template (E7). McNemar p = 0.0625; template-cluster interval [0, +0.25].
- Dev: 2 vs 2.
- **Blind: 2 vs 2**, the identical task set. 25 more steps (V1-continued) also gave 2/60.
- Cause: sparse reward. 13/220 useful groups, 11 updates in 4.2 h.

**4. Which failures prevented Qwen from matching DeepSeek?** — **BLOCKED** for the comparison itself.
- Qwen's own blind failures are measured (SECOND_FINAL_AUDIT.md):
  - V2: F1 wrong content 36, F6 failing commands 14.
  - Base: F5 19, F9 16, F1 13.
- Without DeepSeek traces, no claim is made about which of these DeepSeek avoids.

**5. Which scientific papers provided useful solutions?** — **CONDITIONAL GO.**

| Paper | Idea | Result here |
|---|---|---|
| DeepSeek-R1 | cold-start SFT before RL | Fixed training reward sparsity, and SFT alone gave the blind gain |
| SWE-smith | keep only demonstrations that pass the real verifier | All 300 kept demos passed |
| Yue et al. (2504.13837) | RL is bounded by base coverage | Consistent with V1's failure |
| Cai et al. (2606.22317) | guidance before RL | Consistent with V1's failure |
| DAPO | dynamic sampling | Did **not** help on CPU (see Q7) |

**6. Which repository mechanisms were adopted?**
- Adopted:
  - SWE-smith-style **verified-trajectory filtering**: our round-trip of references through the sandbox and verifier;
  - SWE-smith-style **task validation** with failing controls;
  - DAPO-style **dynamic sampling**, already in cheapRL, run as an ablation.
- mini-swe-agent's bash-only harness was tested in Round 1 and rejected (0/8).
- No code was copied from any repository (licences: MIT, MIT, Apache-2.0).

**7. Which investigated techniques failed?**
- **GRPO from base (V1).** Sparse reward; no blind gain.
- **Additional GRPO compute (V1-continued).** No gain.
- **GRPO after SFT.** Blind regression: C10 5/5 lost to `cat > app.db`; entropy 0.24 → 0.10.
- **Dynamic sampling.**
  - +51% useful groups per step.
  - −42% per hour and −30% per token.
  - Same blind result as ordinary sampling (10 vs 11).
- **Rejected on analysis before any run:** clip-higher (strictly on-policy, clip_frac = 0), Dr. GRPO normalisation (rescaling only at G = 4), overlong filtering, reward shaping.

**8. Did Round 2 improve the model?** — **CONDITIONAL GO.**
- V2 beats base and V1 on blind: +8 tasks, 0 losses, p = 0.0078. This is **not** significant after Holm correction (0.070), and the template interval is [0, +0.32].
- The Round 2 *SFT stage* improved the model robustly: +15, Holm 9.2e-4, template interval [+0.05, +0.48].
- The Round 2 *RL stage* made it worse.

**9. Did the improvement come from RL, SFT, additional training or the harness?** — **SFT.**

| Ruled out | Evidence |
|---|---|
| Harness | Frozen before every baseline and identical for every model |
| Additional training | V1-continued, 5.78 h total, = base |
| RL | RL from base = 0; RL after SFT < 0 |

The SFT-only control (17) beats every RL condition.

**10. Did the model generalize to genuinely unseen tasks?** — **CONDITIONAL GO.**
- Yes for unseen *templates*: SFT-only 17/60 on 12 templates that never appeared in training, dev or diag.
- The gains are concentrated in templates that share an idiom with training, such as C9_dedupe ↔ train C3_unique (same `DELETE … MIN(id) GROUP BY`), the A-family generator and JSON repair.
- Git, config, dependency and most L3 templates stay at 0.
- This is **near transfer**, not general engineering competence.

**11. Did pass@k improve or only pass@1?** — **GO (at k = 4).**
- Blind pass@4 at T = 1.0:

| Model | pass@4 |
|---|---|
| Base | 0.033 (the same 2 tasks as greedy; sampling added nothing) |
| SFT-only | 0.233 (12 wins / 0 losses, Holm 9.8e-4) |
| V2 | 0.300 (16 wins / 0 losses, Holm 9.2e-5) |

- Both template intervals exclude 0. The trained models solve tasks base never solved in 5 attempts, so this is not just pass@1 sharpening.
- RL's effect differs by decoding mode: V2 vs SFT is −7 tasks greedy but +4 at pass@4 (p = 0.29, n.s.).
- k = 4 says nothing about large-k coverage.

**12. Which engineering categories favour specialized Qwen?**
- **Against base Qwen:**

| Model | SQLite (C) | Python (A) | Workflow (F) |
|---|---|---|---|
| SFT-only | 10/10 vs 0 | 4 vs 2 | 3 vs 0 |
| V2 | 5 vs 0 | 4 vs 2 | 1 vs 0 |

- **Against DeepSeek:** **BLOCKED.**

**13. Which categories still favour DeepSeek?** — **BLOCKED.** No DeepSeek measurement exists.

**14. How much local compute was required?** — *Measured* (COMPUTE_ECONOMICS.md).

| Item | Wall time |
|---|---|
| All training | 12.8 h |
| SFT-only model, the best, from base | 1.7 h |
| V2 | 4.3 h |
| V1 | 4.2 h |
| Evaluation (all splits, including blind pass@4) | 8.0 h wall, 25.6 CPU-h |

- Peak RSS was ≤ 3.1 GB on a 15.7 GB laptop, with no GPU.

**15. Did cheapRL reduce the computation needed to achieve equivalent learning?** — **CONDITIONAL GO (compute only).**
- On matched settings and identical tasks, cheapRL ran GRPO steps about 4.7× faster than TRL: 261 vs 1,228 s per step; 2.1× generation throughput; it skips backward when all advantages are 0.
- **Equivalent learning was not demonstrated.** That would require training both to convergence, and the TRL comparison ran 3 steps.

**16. Does simulation assistance add measurable value?** — **UNTESTED.** The optional simulation experiment was not run.

**17. What are the remaining capability limitations?**
1. Semantic correctness: F1 is 31–36 of the remaining failures.
2. Git state reasoning: 0/10 blind for every model; all B failures are failing commands.
3. Structural generalisation beyond trained idioms.
4. RL after SFT narrows behaviour and destroyed transfer on C10.
5. No multi-turn error recovery (Track B UNTESTED).
6. Single seed.
7. A 6-template dev set too small to guide checkpoint selection.

**18. Is the evidence strong enough to claim competitive small-model intelligence?** — **NO GO.**
- There is no DeepSeek comparison (BLOCKED).
- The best model solves 28% of blind tasks with near-transfer gains, on a single seed.
- Defensible claim: *SFT on verifier-filtered demonstrations raised a 0.5B model from 3% to 28% on a sealed, unseen-template engineering benchmark, using about 1.7 h of laptop CPU.*
- Not defensible: any claim about competitiveness with frontier models, or about RL-driven learning.

**19. What is the most promising next scientific experiment?**
- Hold everything else fixed and study the **SFT → RL interaction**, with ≥ 3 seeds:
  - **(a) Rejection-sampling fine-tuning** on SFT's own verified successes, as an explicit supervised objective. This tests whether self-generated data adds transfer without the RL narrowing.
  - **(b) GRPO from SFT with a KL penalty to the *SFT* policy** (not to base), plus an entropy floor. This tests whether the C10-type regression is preventable.
- In both cases:
  - select on a larger dev set (≥ 12 templates);
  - evaluate on a freshly generated sealed blind set;
  - run DeepSeek once an authorized endpoint exists.
- Also: SFT data that covers more *structures*, especially git state and config, since transfer followed the training idioms.

## Model identities (frozen; sha256 of the adapter files)

| Model | File | sha256 |
|---|---|---|
| Base | Qwen/Qwen2.5-Coder-0.5B-Instruct @ `ea3f2471cf1b1f0db85067f1ef93848e38e88c25` | (HF revision) |
| cheapRL-Qwen-Engineer-V1 | `results/phase6/train/v1/adapter_step055.pt` | `0cee41edb1c15edb2b5dc5ce35eea28ee09cb51379202697fa4b94032866d90a` |
| V1-continued | `results/phase6/train/v1/adapter_step080.pt` | `31c5a2a1b7648aa73ac6f35feef43ac61e72678c5016e7c88655f68f1248e294` |
| SFT-only | `results/phase6/train/sft/adapter_final.pt` | `da805fdbeb6b59f5765d11a6dd50d3c7129d65b4cf2470154b2543e569eca6f6` |
| cheapRL-Qwen-Engineer-V2 | `results/phase6/train/v2/adapter_step025.pt` | `b7328923e867949fd928dc86ed15ebf234f10c31ab5bdf551add6ef52dd17d65` |
| V2-ordinary | `results/phase6/train/v2ord/adapter_step025.pt` | `9eb9d7ca2c0089f7cc8022bb00feb9adca4cbb7de2df93c6195b3c52420e9600` |

## Frozen dataset hashes (`results/phase6/tasks/manifest.json`)

| Split | sha256 |
|---|---|
| train | `d35ea3e2d481102df1d4a4f94651803e3cef5b03497ba0c58472de7d8252d6a2` |
| dev | `1a3050350df31e07d245adea505fb4d0b8ee567979ab7e12fa7cafca44bdfe5c` |
| diag | `6650480124b10b79b7832130004eede42b0f4a0d8c0eafdee50ca2a39d4ca2b2` |
| blind | `1a6fc26eaec33b11efe54399cc5532ffbb4df563f1aa5ff71406fd976911bd28` |

## Reproduction commands (bash syntax, from the repository root; Windows host with WSL bubblewrap)

```
# benchmark (deterministic; regenerates byte-identical task files) and validation
python -X utf8 scripts/phase6/bench.py build
python -X utf8 scripts/phase6/bench.py manifest
python -X utf8 scripts/phase6/validate.py
# Round 1
IDS=$(python -c "print(','.join(l.strip() for l in open('results/phase6/signal_ids.txt') if l.strip()))")
python -X utf8 scripts/phase6/evaluate.py --split train --tag base_coder_signal_k4 --ids "$IDS" --k 4 --temperature 1.0 --max_new 320 --batch 16
python -X utf8 scripts/phase6/signal_report.py base_coder_signal_k4
python -X utf8 scripts/phase6/train.py --tag v1 --steps 60 --max_hours 5.5 --lr 2e-5 --G 4 --prompts_per_step 4 --max_new 320 --temperature 1.0
# Round 2
python -X utf8 scripts/phase6/sft.py roundtrip
python -X utf8 scripts/phase6/sft.py train --tag sft --epochs 2 --lr 1e-4 --batch 4
python -X utf8 scripts/phase6/train.py --tag v2 --init_adapter results/phase6/train/sft/adapter_final.pt --dynamic --steps 25 --max_hours 2.5 --lr 2e-5 --G 4 --prompts_per_step 4 --max_new 320 --temperature 1.0 --snap_every 10
python -X utf8 scripts/phase6/train.py --tag v2ord --init_adapter results/phase6/train/sft/adapter_final.pt --steps 25 --max_hours 2.5 --lr 2e-5 --G 4 --prompts_per_step 4 --max_new 320 --temperature 1.0 --snap_every 10
python -X utf8 scripts/phase6/train.py --tag v1 --steps 80 --max_hours 2.5 --lr 2e-5 --G 4 --prompts_per_step 4 --max_new 320 --temperature 1.0
..\competitors\.venv-trl\Scripts\python.exe -X utf8 scripts/phase6/trl_matched.py --steps 3
# evaluation (example; every eval tag in results/phase6/eval/<tag>/config.json records its arguments)
python -X utf8 scripts/phase6/evaluate.py --split blind --tag blind_v2 --adapter results/phase6/train/v2/adapter_step025.pt
python -X utf8 scripts/phase6/evaluate.py --split blind --tag blind_v2_k4 --adapter results/phase6/train/v2/adapter_step025.pt --k 4 --temperature 1.0
# analysis
python -X utf8 scripts/phase6/stats.py blind_base blind_v1 blind_v1cont blind_sft blind_v2 blind_v2ord
python -X utf8 scripts/phase6/audit.py blind_base blind_v1 blind_sft blind_v2
python -X utf8 scripts/phase6/trainstats.py v2 v2ord v1:1-55 v1:56-80
```

**Execution traces.** Every evaluated sample is in `results/phase6/eval/<tag>/rows.jsonl` (text, parsed-action validity, verifier detail, sandbox output). Every training completion is in `results/phase6/train/<run>/samples.jsonl`.

**Commits.** All on `phase6/specialized-intelligence`, local only, never pushed: `3b6745c`, `35779f4`, `331f2a3`, `c87ce6a`, `64aafc4`, plus the final report commit.
