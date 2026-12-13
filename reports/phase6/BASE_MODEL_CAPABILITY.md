# BASE MODEL CAPABILITY — Qwen2.5-Coder-0.5B-Instruct (rev `ea3f2471`)

Harness v1 (one-shot actions), greedy decoding, `max_new=384`, CPU (i5-1155G7, 4 threads), fp32.
Raw data: `results/phase6/eval/base_coder_{dev,diag}/rows.jsonl` and `summary.json`.

## Headline
| split | pass@1 | 95% Wilson CI | solved | invalid actions | truncated at 384 tok |
|---|---|---|---|---|---|
| dev (30, all L2) | **0.067** | 0.018 – 0.213 | 2 | 16.7% | 23.3% |
| diag (60) | **0.100** | 0.047 – 0.202 | 6 | 5.0% | 41.7% |

### By category (diag)
| A Python | B Git | C SQLite | D Config | E Deps | F Workflows |
|---|---|---|---|---|---|
| 3/10 | 0/10 | 0/10 | 3/10 | 0/10 | 0/10 |

### By level (diag)
| L1 | L2 | L3 |
|---|---|---|
| 6/25 | 0/5 | 0/30 |

### By template
- **Solved:** A7 formatting 3/5, D7 rename JSON key 3/5, B6 revert (dev) 2/5.
- **0/5 on every other held-out template.**

## What the model does (failure modes, greedy; dev + diag = 90 tasks)
| outcome | dev | diag |
|---|---|---|
| pass | 2 | 6 |
| ran, but the verifier rejected the result | 18 | 26 |
| ran a truncated (cut-off) action | 5 | 24 |
| no executable action (invalid) | 5 | 3 + 1 truncated |

### 1. Degenerate repetition
This is the main cause of truncation. Under greedy decoding the model often loops:
- the same three bash blocks repeated until the token limit (B7 tag);
- `.quantize(...)` chained without end (A7 formatting).

### 2. Explanations after the answer
Correct-looking code is followed by long "### Explanation" sections. These are harmless to the parser, but they use
up the token budget.

### 3. Wrong kind of action
- It runs the tests instead of changing anything.
- It copies the system prompt's placeholder `FILE path/to/file` literally.

### 4. Plausible but wrong edits
- Python: rewriting a module but changing other functions in it, so the distractor checks fail.
- SQL: forgetting the table rebuild that SQLite needs.
- Git: tagging HEAD instead of the requested commit.

### 5. Multi-step tasks (category F, all L3)
**No success.** These need several coordinated changes, for example a code edit plus a commit, or a schema change
plus a code change.

## Cost (this machine)
| | dev | diag |
|---|---|---|
| median prompt length | 458 tokens | 394 tokens |
| wall time per task (greedy, batch 8) | 30.8 s | 33.7 s |
| of which generation | 29.3 s | 32.7 s |
| of which sandboxed act + verify | 1.5 s | 1.0 s |
| CPU seconds per task | 95 | 88 |
| generated tokens per success | 3,027 | 2,377 |
| peak RSS | 2.9 GB | 2.8 GB |

## Interpretation
- **Capability is mostly limited to level-1 single-file edits.**
- **Nothing at level 3.** The 0.5B coder solves 0 of the 30 L3 diag tasks.
- **Greedy decoding loops are a major, fixable failure.** They cause about 40% truncation on diag. Truncated answers
  cannot pass, unless the useful part came first.
- **Format is not the bottleneck.** Invalid actions are 5% on diag under harness v1.
- **The gap is real but narrow for RL.** It suggests RL could teach the model to stop, to edit only what is needed,
  and to act rather than "run tests". The very low success rate means most GRPO groups will have zero variance. See
  LEARNING_SIGNAL_DIAGNOSTICS.

## Not measured
- **Historical control, general Qwen2.5-0.5B-Instruct:** not run in Round 1. The CPU time went to RL training. It is
  listed as UNTESTED unless Round 2 time allows.
- **DeepSeek:** BLOCKED (see DEEPSEEK_BASELINE).
