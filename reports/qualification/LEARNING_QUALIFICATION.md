# Learning qualification

**Status: learning superiority is UNTESTED.** No learning claim is made. Systems speed is not learning (spec §1).

## Pre-training baseline (condition A: frozen base policy)

Greedy decoding, ≤ 320 new tokens. Every answer was verified in the bwrap sandbox and rescored with the infra-safe client (FAILURE_ATLAS #20).

| split | pass@1 | solved | by family |
|---|---|---|---|
| sealed (30) | **3/30 = 10%** | gen-05, dep-04, cfg-01 | codegen 1/5, repair 0/5, deps 1/5, config 1/5, SQL 0/5, OOD 0/5 (abstention 0/1) |
| dev (20) | **6/20 = 30%** | dev-011, 014, 015, 017, 018, 019 | codegen 1/2, deps 0/6, config 2/6, repair 3/6 |

Raw data: `results/qualification/eval_{sealed,dev}_base_k1_t0.0.rescored.jsonl` (answers included) and `*.rescored.summary.json`.

**Observed failure modes in the base model:**
- Wrong logic, e.g. `tail_items` returns `[]` when n ≥ len.
- Dependency orders that violate constraints.
- SQL missing the status filter.
- No abstention: on the impossible task it produced an invalid assignment.
- Truncation at 320 tokens on 2/30 sealed answers.

These outputs are executable and graded on behaviour; formatting alone never passes.

**pass@k before training: UNTESTED (time-boxed).** It is supported by `eval_tasks.py --k 4 --temp 0.8`.

## Conditions A–G

| condition | status |
|---|---|
| A: frozen base | **measured** (above) |
| B: TRL SFT | UNTESTED |
| C: TRL GRPO | pipeline validated, 4 steps (END_TO_END_BENCHMARK); no learning run |
| D: cheapRL SFT | UNTESTED |
| E: cheapRL GRPO | pipeline validated, 4 steps; no learning run |
| F: cheapRL GRPO + dynamic sampling | implemented (`--dynamic_sampling`: up to 3× resampling until groups carry signal); not run |
| G: RFT | UNTESTED |

Fixed-data, fixed-compute and fixed-outcome comparisons are all **UNTESTED.**

**Why not run:**
- One GRPO step costs 25–60 s on this CPU at G=4 with one prompt.
- In the 4-step runs only 1 of 4 groups had mixed rewards, consistent with a 10–30% base pass rate.
- A run with enough informative updates to detect a 3–5 task change on 30 sealed tasks needs about 200 steps × 2 prompts. That is about 3–5 h per condition per seed.
- 3 seeds × 4 conditions is far beyond the 5-hour budget.

## Prepared, resumable extended-learning experiment

```
python scripts/qualification/qualify.py extended-learning --seeds 0,1,2 --steps 200
python scripts/qualification/qualify.py resume        # continues each run from its checkpoint
```

**Predeclared plan, written before any training:**
- Hyperparameters were fixed before any training: lr 1e-5, LoRA r8, G = 4, 2 prompts/step, T = 1.0, ≤ 128 tokens, β = 0. They were never tuned on sealed outcomes.
- Runs per seed: cheapRL GRPO, cheapRL GRPO + dynamic sampling, and TRL GRPO matched.
- **Dev:** evaluated at the end of each run; it is the only place shaped metrics may be read.
- **Sealed:** scored once per finished run, with greedy pass@1 and McNemar's test against the base (`scripts/repair/mcnemar.py`).
- **Reward:** binary only.
- **Checkpoints:** LoRA, optimizer and step are saved after every step. A resume with a changed config is refused.
- **Per-step diagnostics:**
  - reward mean / variance, mixed groups, advantages;
  - ratio min / max, clip fraction, grad norm, update norm;
  - EOS rate, mean length, −logp per token (entropy proxy);
  - stage timings.

## Guard against the previous failure

The letter-preference collapse (Phase 2/3) is structurally excluded:
- There is no multiple choice anywhere in the data.
- Rewards come only from hidden executable tests.
- The sealed set is frozen by hash and validated against empty, echo and `IMPOSSIBLE` answers.
- The sealed set is never read during training.
