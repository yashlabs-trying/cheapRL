# Phase 6 progress log

Branch `phase6/specialized-intelligence` (from `5865432`). Primary model Qwen2.5-Coder-0.5B-Instruct @ `ea3f2471`.

## Benchmark
- Templates A–F (60 templates; 10 per category) in `scripts/phase6/tasks_*.py`; builder `bench.py`; harness `env.py`.
- Admission: reference must pass; empty / fabricated_success / copy_prompt / destroy controls must fail.
- Bugs found while building (all in the generator, fixed before freezing): JSON args embedded as Python literals
  (A9), nested quoting in verifier messages (B2, D1/D3/D7), no-op updates admitting empty controls (C2 → `Reject`
  redraw), bin/ working directory (E4), untracked `__pycache__` breaking clean-tree checks (F1/F10 → `status()`
  ignores bytecode caches, verifier child Python uses `-B`). A host-side `compile()` of every verifier now runs at
  generation time.
- Full rebuild of all 450 tasks under the final harness: see `results/phase6/tasks/build.log`.

## Harness v1 (frozen before any baseline number is reported)
- First prompt (single ```bash block) gave 0/8 greedy: Coder-0.5B answered with `python3 test_x.py` only (it
  treats the block as "how to run", not "what to change"). Harness v1 accepts whole-file blocks: a fenced block
  whose preceding line names a file path is written as that file (aider "whole" convention); the first shell block
  runs afterwards. Identical parser for every model (Qwen, DeepSeek). Smoke test (8 train tasks, k=4, T=0.8):
  pass@4 0.125 — sparse but non-zero signal.
- Smoke-test runs used train tasks only; no dev/diag/blind task was seen during harness design.

## Frozen manifests (2026-12-13)
- train d35ea3e2d481102df1d4a4f94651803e3cef5b03497ba0c58472de7d8252d6a2
- dev 1a3050350df31e07d245adea505fb4d0b8ee567979ab7e12fa7cafca44bdfe5c
- diag 6650480124b10b79b7832130004eede42b0f4a0d8c0eafdee50ca2a39d4ca2b2
- **blind (SEALED)** 1a6fc26eaec33b11efe54399cc5532ffbb4df563f1aa5ff71406fd976911bd28

## Round 1 (2026-12-13)
- Signal (30 train tasks, k=4, T=1): p = 3/120; expected useful-group rate 6.8%.
- V1 GRPO (lr 2e-5, 4x G4, max_new 320): stopped at step 55/60 by the 1,200 MB free-RAM guard; 11 updates,
  13/220 useful groups, 14/880 successes. Dev selection: steps 20/40/55 all 2/30 (= base); tie-break -> step 55.
- Diag (greedy): base 6/60, V1 11/60; all 5 wins on one unseen template (E7_stdlib_shadow); McNemar p 0.0625.
- Failure audit: F2 sparse reward (impact), F9 repetition 46%, F5 env comprehension 24%, F1 22%; RL raised F4 2 -> 9.

## Round 2 (decided before any Round 2 training; see RESEARCH_DECISION_MATRIX.md)
- SFT on 300/300 round-tripped train references (2 epochs, lr 1e-4): 6,046 s. SFT-only dev 2/30, invalid 0%,
  truncated 0% (base: 16.7% / 23.3%).
- V2 = SFT + GRPO with dynamic sampling (25 steps / 2.5 h); V2-ordinary = same without dynamic sampling;
  V1-continued = V1 resumed to step 80 (same 25-step budget); TRL matched 3 steps.

## Frozen before unsealing the blind set (2026-12-14)
- Dev pass@1: base 2, V1 2, SFT 2, V2 s10/s20/s25 2/2/2, V2-ordinary 3, V1-continued(80) 2 (of 30).
- V2 = v2/adapter_step025.pt (pre-registered tie-break: latest). V2-ordinary and V1-continued use final steps.
- TRL matched (3 steps, same first 12 tasks): 3,683 s train wall vs cheapRL V1 steps 1-3: 784 s.
- Blind sha256 re-verified = 1a6fc26e...; no prior eval/train artefact references a blind task.
- Blind plan: greedy on base, V1, SFT, V2, V2-ordinary, V1-continued; pass@4 (T=1.0) on base, SFT, V2.

## Blind (unsealed once, 2026-12-14, after commit 64aafc4)
- Greedy pass@1: base 2, V1 2, V1-continued 2, SFT 17, V2 10, V2-ordinary 11 (of 60).
- pass@4 (T=1): base 0.033, SFT 0.233, V2 0.300.
- The base pass@4 run was interrupted at 4/60 (exit 4, no traceback) and resumed; rows are append-only per task.
- No training, selection or harness change after any blind result.
