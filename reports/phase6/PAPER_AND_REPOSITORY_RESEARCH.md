# Paper and repository research (Round 2, spec §19)

**Scope.** This research was aimed at the failure classes measured in Round 1 (see FIRST_FAILURE_AUDIT.md).
- **F2, sparse reward.** Base pass rate at training temperature was 2.5%. V1 training had 13 useful groups out of 220.
- **F9, repetition and overlong output.** This is 46% of base diagnostic failures.
- **F5, misreading the environment.** This is 24%: SQL typed as shell commands, calling the absent sqlite3 CLI, wrong paths.
- **F1, wrong edits.** This is 22%: the edit is plausible but wrong.

**How sources were read.** Sources were read on 2026-12-13 through a web-fetch sub-agent, using the primary paper pages and official repository READMEs. Repository pages were read at their default branch on that date; no commit was checked out, so no revision hash is recorded. **No code was copied from any source.** Every mechanism adopted below is a re-implementation of an idea in our own existing code. Where a page could not be read, the claim is marked *(unverified)*.

## Sources

| # | Source | URL | Licence | What it says that matters here |
|---|---|---|---|---|
| 1 | SWE-smith (Yang et al., 2025) | https://arxiv.org/abs/2504.21798, https://github.com/SWE-bench/SWE-smith | MIT | Generates tasks by injecting bugs (LM rewrites plus 13 procedural AST transforms). A candidate is kept only if it breaks at least one test that passed before. Training trajectories are **filtered to successful ones** before SFT. SWE-agent-LM-7B (Qwen2.5-Coder-7B, about 2k trajectories, SFT only) reaches 15.2% on SWE-bench Verified. |
| 2 | DAPO (Yu et al., arXiv 2503.14476) | https://arxiv.org/abs/2503.14476, https://github.com/BytedTsinghua-SIA/DAPO | Apache-2.0 (repo) | Clip-higher (ε_high 0.28), dynamic sampling (drop or redraw groups whose rewards are all 0 or all 1), token-level loss, overlong filtering and soft overlong penalty. Its AIME ablation attributes the largest single gain (+8 points) to dynamic sampling. Setting: 32B model, 16 samples per prompt. |
| 3 | DeepCoder (Luo et al., 2025) | https://huggingface.co/agentica-org/DeepCoder-1.5B-Preview, https://github.com/rllm-org/rllm | Apache-2.0 (rLLM) | DeepCoder-14B reaches 60.6% LiveCodeBench pass@1, starting from R1-Distill. Offline difficulty filtering and an iterative context-length curriculum are described in the blog post *(unverified: the blog page could not be read)*. |
| 4 | Dr. GRPO (Liu et al., arXiv 2503.20783) | https://arxiv.org/abs/2503.20783, https://github.com/sail-sg/understand-r1-zero | Apache-2.0 *(unverified)* | GRPO's per-response 1/\|o\| normalisation and the std normalisation of advantages add a length bias and a difficulty bias. Removing both stops incorrect answers from growing longer and longer. |
| 5 | DeepSeek-R1 (Nature 645, arXiv 2501.12948) | https://www.nature.com/articles/s41586-025-09422-z | paper | Rule-based verifiable rewards. **Cold-start SFT** before RL fixes readability and format problems of pure RL (R1-Zero). Rejection-sampling SFT, then a second RL stage. Distilling into small models beats running RL directly on them. |
| 6 | mini-swe-agent | https://github.com/SWE-agent/mini-swe-agent | MIT | A bash-only agent with linear history. Each action runs in a fresh subprocess. No tool-calling API is needed, and there is a format-error limit of 3. The argument is that a minimal harness is enough for capable models. |
| 7a | Yue et al. (arXiv 2504.13837, NeurIPS 2025) | https://arxiv.org/abs/2504.13837 | paper | RLVR raises pass@1, but the **base model wins at large-k pass@k**: RL gains stay within the base model's coverage, and distillation can add new patterns. |
| 7b | Cai et al. (arXiv 2606.22317, Jun 2026, preprint) | https://arxiv.org/abs/2606.22317 | paper | Boundary-aware curriculum: use pass@k to find the capacity boundary, give teacher guidance on near-boundary examples, then run RL. The abstract reports pass@256 +9.8 over base and +10.3 over vanilla RLVR. |
| 8 | Rejection fine-tuning / STaR family (Zelikman et al., 2022; R1's rejection-sampling SFT) | https://arxiv.org/abs/2203.14465 | paper | Fine-tune on self-generated **verified-successful** samples. This is an explicit supervised objective, not off-policy RL. |

## What each source implies at our scale (0.5B model, 4 CPU threads, about 4–5 min per 16-sample step)

**1. The base model can't produce the training signal RL needs** (sources 5, 7a, 7b).
- The base model passed 3 of 120 samples on 30 train tasks.
- V1 spent 4.2 h and made 11 optimizer updates. 207 of 220 groups (94%) carried no gradient.
- Yue et al. predict that RL cannot reach tasks outside the base model's coverage.
- In our signal run, 27 of 30 train templates had zero successes in 4 samples. R1, SWE-smith and Cai et al. all put supervised data first, from verified demonstrations or a teacher, and run RL afterwards.
- Our training references are already **verified executable solutions** (each one passed admission). They are the cheapest correct "teacher" available, they cost no model inference, and DeepSeek is BLOCKED anyway.

**2. Dynamic sampling** (sources 2, 3) targets F2/F3 directly.
- When P(useful) is about 6%, redrawing all-zero groups is mostly wasted generation: a redraw costs a full rollout of about 4 min and succeeds about 6% of the time.
- It becomes worthwhile only once p sits in the useful window (roughly 0.1–0.9).
- This matches DeepCoder's offline difficulty filtering: drop tasks the current policy always or never solves.
- cheapRL already implements dynamic sampling, and redraw costs are counted (`draws`, `generated_tokens`).

**3. Overlong and repetition handling** (sources 2, 4) targets F9.
- DAPO masks truncated samples or penalises them softly. Dr. GRPO argues the length bias is what makes wrong answers long.
- In our setting truncation almost always comes with a **repetition loop** (25 of 26 truncated diagnostic failures were classified F9).
- With outcome reward, a truncated sample gets reward 0 and a negative advantage inside a mixed group, so it is already discouraged.
- Masking it, as DAPO does, would *remove* that pressure. We therefore do **not** adopt overlong filtering.
- SFT demonstrations that end with `<|im_end|>` straight after one action teach termination directly.

**4. Harness minimality** (source 6).
- Our harness is already minimal: one reply, at most one shell block plus whole-file writes.
- The bash-only variant tested in Round 1 scored 0/8, because the model just ran tests. The FILE + bash format scored 0.125 pass@4 on the same 8 tasks.
- The harness is **frozen**. Changing it in Round 2 would confound the comparison with V1, and it must stay identical for DeepSeek.

**5. Dr. GRPO objective changes** (source 4).
- With 4 samples per group and binary rewards, a mixed group has std ≥ 0.43. Dropping std normalisation therefore scales the advantages of mixed groups by at most about 2.3×, which works like a learning-rate change.
- cheapRL's loss is already token-level and summed over the group, as in DAPO.
- The expected effect is small, and it doesn't address the measured failures, so this is not adopted.

**6. Clip-higher** (source 2).
- cheapRL does one optimizer update per rollout batch, so it is strictly on-policy: the ratio is 1 and clipping never activates. V1 logged `clip_frac` = 0 at every step.
- Clip-higher therefore cannot have any effect here. **Not adopted.**

**7. Rejection fine-tuning on V1's own successes** (source 8).
- V1 produced only 14 verified successes, 11 of them on distinct tasks. That is too few to matter next to 300 verified references.
- It is kept as a later idea for after SFT, when self-generated successes would be plentiful.

## Repository mechanisms considered for adoption

| Mechanism | From | Adopted? | Where in our code |
|---|---|---|---|
| Keep only demonstrations that pass the real verifier | SWE-smith (trajectory filtering), R1 (rejection sampling) | **Yes** | `scripts/phase6/sft.py roundtrip`: each reference is wrapped in the harness format and run through the same sandbox and hidden verifier; only passing demonstrations are kept. |
| Validate tasks with controls (reference must pass, injected-bug controls must fail) | SWE-smith ("must break ≥1 test") | Already in place since Round 1 | `env.admission()`: the reference must pass and 4 negative controls must fail. |
| Dynamic sampling (redraw zero-variance groups, counting the cost) | DAPO | **Yes, as an ablation** | `cheaprl/training/trainer.py` `dynamic_sampling`, `max_resample`; switched on with `train.py --dynamic`. |
| Bash-only minimal agent | mini-swe-agent | Tested in Round 1, rejected (0/8) | `PROGRESS.md`, harness v1 rationale |
| Overlong filtering / soft overlong penalty | DAPO | No (would remove the pressure against loops; see 3) | — |
| Clip-higher | DAPO | No (no effect when strictly on-policy; see 6) | — |
| No std / no length normalisation | Dr. GRPO | No (scale-only effect at G=4; see 5) | — |
| Multi-node RL infrastructure (rLLM, veRL) | DeepCoder / DeepSWE | No (needs ≥64 GPUs; spec forbids GPUs) | — |
