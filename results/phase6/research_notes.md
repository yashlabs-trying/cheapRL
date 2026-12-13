# Research notes (gathered during Round 1 compute; decisions are made only after the first failure audit)

Sources were read by a web-fetch sub-agent on 2026-12-13. Entries marked (unverified) were not confirmed on the page.

## Papers
- **DAPO** (Yu et al., arXiv 2503.14476, Mar 2025). Clip-Higher (ε_low 0.2, ε_high 0.28); dynamic sampling (resample
  until no all-0/all-1 groups); token-level loss; overlong filtering + soft overlong punishment; no KL. Qwen2.5-32B,
  16 samples/prompt. AIME24 ablation: naive GRPO 30 → +overlong filter 36 → +clip-higher 38 → +soft overlong 41 →
  +token-level 42 → +dynamic sampling 50.
- **Dr. GRPO** (Liu et al., arXiv 2503.20783, Mar 2025). Removes 1/|o| length normalisation and std normalisation of
  advantages; argues GRPO's length bias inflates wrong-answer length. 43.3% AIME24 with a 7B base.
- **DeepSeek-R1** (DeepSeek-AI, arXiv 2501.12948; Nature 645). R1-Zero: GRPO with rule rewards, KL 0.001, lr 3e-6,
  16 outputs/question; AIME pass@1 15.6 → 77.9. R1 adds cold-start SFT, RL, rejection-sampling SFT, second RL.
  Says reasoning patterns transfer to small models by distillation.
- **Yue et al.** (arXiv 2504.13837, NeurIPS 2025 oral). RLVR beats base at pass@1 but the base wins at large-k pass@k;
  gains bounded by base coverage; six RLVR algorithms similar; distillation can add new patterns.
- **Cai et al.** (arXiv 2606.22317, Jun 2026, preprint). Boundary-aware curriculum: pass@k locates the capacity
  boundary, teacher guidance on near-boundary examples, then RL; abstract: pass@256 +9.8 over base, +10.3 over
  vanilla RLVR.
- **DeepCoder** (Luo et al., 2025; blog unreadable, rllm README): DeepCoder-14B 60.6% LiveCodeBench pass@1 from
  R1-Distill-Qwen-14B. Training recipe details (GRPO+, filtering, overlong) (unverified).

## Repositories (licences checked)
- **SWE-smith** — MIT. Synthesises task instances by bug injection (LM modify / LM rewrite / 13 procedural AST
  transforms / PR mirror / combine); keeps only candidates that break ≥1 passing test; ~50k instances from 128 repos;
  SWE-agent-LM-7B (Qwen2.5-Coder-7B, ~2k trajectories, SFT) 15.2% Verified; 32B 40.2%.
- **mini-swe-agent** — MIT. Bash-only agent, linear history, each action a fresh `subprocess.run`, no tool-calling
  API needed; format-error limit 3. README claims >74% SWE-bench Verified (model unspecified on page).
- **rLLM** — Apache-2.0 (archived; moved to rllm-org/rllm). DeepSWE (Qwen3-32B, RL only) 42.2% pass@1 Verified;
  needs ≥64 GPUs. RL hyper-parameters not on the fetched pages.

No code was copied from any repository; ideas only.
