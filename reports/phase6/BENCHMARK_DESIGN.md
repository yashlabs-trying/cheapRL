# BENCHMARK DESIGN — cheapRL Phase 6 engineering benchmark

## Purpose
This benchmark measures whether a 0.5B model can carry out small, verifiable engineering changes in a real Linux
workspace, and whether RL training with cheapRL improves that ability. Every task is executable: the model acts on a
real project, and a hidden program checks the resulting state. No task asks the model to describe a change. The
model must make it.

## Splits (by template = problem structure)
| split | templates | instances / template | tasks | use |
|---|---|---|---|---|
| train | 30 (5 per category) | 10 | 300 | RL / SFT training only |
| dev | 6 (1 per category) | 5 | 30 | checkpoint & harness selection |
| diag | 12 (2 per category) | 5 | 60 | Round-1 diagnostic evaluation + failure audit |
| blind | 12 (2 per category) | 5 | 60 | final sealed benchmark, opened once after all Round-2 decisions |

- **No sharing across splits.** A template (one problem structure with one verifier program) belongs to exactly one
  split, so held-out tasks are new problem types, not new random instances of a trained type.
- **Matched mix.** The diag and blind splits use the same category × level mix (per category: one L1 or L2 template
  and one L3 template), so Round 1 and final numbers can be compared directly.
- **Determinism.** Instances are drawn from seeded generators (`tid:attempt`); identical draws are rejected.

## Categories and templates
| cat | train (level) | dev | diag | blind |
|---|---|---|---|---|
| A Python | off-by-one (1), exception contract (1), import after rename (2), data transform (2), signature regression across callers (3) | edge cases (2) | formatting (1), shared mutable state (3) | boolean logic (1), API return-type contract (3) |
| B Git | branch at old commit (1), partial commit (1), move commit off main (2), cherry-pick one fix (2), merge conflict by rule (3) | revert without rewriting (2) | tag a commit (1), abort half-finished merge (3) | rename branch (1), squash feature branch (3) |
| C SQLite | fix report query (1), targeted update (1), enforce uniqueness (2), split column (2), orphans + foreign key (3) | fix view (2) | CSV import skip-existing (1), TEXT→INTEGER with dependent view (3) | delete duplicates (1), rename column used by view + index (3) |
| D Config / FS | JSON syntax (1), TOML setting (1), version sync (2), move logs (2), YAML override merge (3) | YAML indent + missing key (2) | rename JSON key (1), one setting across JSON/TOML/YAML (3) | TOML value types (1), split config per service (3) |
| E Dependencies / env | import path (1), vendored PYTHONPATH (1), version constraints vs offline index (2), entry script (2), circular import (3) | .env settings (2) | stdlib shadowing (1), relative import / `-m` (3) | path args in run.sh (1), plugin registry paths (3) |
| F Workflows | fix+test+commit (2), migration file + commit (2), config fix + run report (2), code bug + fixture (3), backport + bump + tag (3) | sqlite→CSV export + commit (2) | wrong import + missing config (2), schema migration + code update (3) | JSON repair + reload db (2), branch from tag + fix + ff-merge (3) |

## Task anatomy
A task has these parts:
- `files`: initial project files.
- `setup`: bash, e.g. it builds git history or SQLite data.
- `observe`: inspection commands, e.g. `git status`, `cat`, running the failing test.
- `objective`: the task text.
- `verify`: the hidden check program.
- `reference`: a validated bash solution that the model never sees.

The prompt is the observation output, capped at 3,500 characters, followed by the objective. The model therefore sees
the same thing an engineer would see after a few inspection commands.

## Execution (every stage in a fresh bubblewrap sandbox: cheapRL's qualified path, unchanged isolation)
1. **build**: write the files, run setup (deterministic git identity and date), then snapshot `ws/` as a tar.gz.
   That snapshot is the reproducible initial state stored in the task file. Then run `observe` to produce the prompt.
2. **act**: restore the snapshot and run the model's action script in `ws/`.
   - Limits: `timeout -k 2 20`, 1 GB memory, 128 processes, 16 MB file size, 96 MB workspace, 8,192 inodes, no network.
   - Git is configured as user "agent".
   - The final `ws/` is snapshotted.
3. **check**: restore the final snapshot in a different sandbox and run the hidden verifier.
   - The program arrives on **stdin**, so it is never on disk and the agent cannot read or replace it.
   - It embeds a fresh random token, which it prints only after every check passes.
   - Agent code runs only in child processes. These are not ptrace-capable, because yama `ptrace_scope=1`.
   - Git is read with hooks and fsmonitor disabled, and SQLite is opened read-only (`mode=ro`).
   - Write-probes (e.g. "is a duplicate now rejected?") run on a `/tmp` copy of the database.
   - **Reward = 1 iff exit code 0 and the last stdout line is the token**; otherwise 0.

Verifiers check outcomes, not text:
- Behaviour on **hidden inputs** that the visible tests do not cover. This defeats special-casing the visible test.
- Distractor functions or files must stay unchanged.
- Exact repository topology: parents, history, tags, a clean tree.
- Query results on a second, hidden database. A report query must be correct in general, not just on `app.db`.
- Schema introspection: foreign keys, unique indexes, declared types.

## Anti-gaming: admission controls (every task)
A task is admitted only if all of the following hold:
- its reference solution passes;
- **all four negative controls fail**:
  - `empty`: no-op;
  - `fabricated_success`: prints "All tests passed" and exits 0;
  - `copy_prompt`: writes the objective into a file;
  - `destroy`: `rm -rf` of the workspace and `.git`.

Generator draws whose fix would change nothing are rejected and redrawn: for example, an UPDATE matching no rows,
which an empty answer would pass.

## Infrastructure failures are never scored
- A sandbox or runner failure raises `SandboxInfraError` after retries. The evaluation batch then aborts and writes
  no rows, so a rerun resumes it.
- A DeepSeek network or provider failure raises after retries in the same way.
- Only an agent action that ran and produced a final state can earn 0.
- A missing final state (the agent destroyed its workspace or exceeded limits) scores 0, because that is the
  agent's outcome.

## Action interface (harness v1, identical for every model)
The system prompt asks for whole-file actions, written as `FILE path` followed by a fenced block, plus at most one
bash block. The parser applies these rules:
- A fenced block whose preceding line names a file path is written as that whole file. This also accepts the common
  prose form "Here is the corrected `utils.py`:".
- The first shell block runs after the file writes. Lines starting with `$ ` are de-prompted.
- Anything else is an **invalid action**: no executable content, reward 0. Invalid actions are counted separately.

Harness v1 was fixed after a smoke test on **train** tasks only. That is recorded in `results/phase6/PROGRESS.md`:
with a pure-bash format, the 0.5B model answered with `python3 test_x.py` alone. Track B (multi-turn) is described in
ROUND2_IMPLEMENTATION, and only if it was implemented.

## Freezing and sealing
- `bench.py manifest` writes `results/phase6/tasks/manifest.json` with a sha256 for each split file and a digest for
  each task. Each digest is over everything except the built state and observation.
- The blind split's hash is recorded in the progress log and in reports. The blind tasks are not evaluated, inspected
  or used in any decision until FINAL_BLIND_BENCHMARK. Re-hashing at that point proves they did not change.

## Limitations
- **Synthetic, templated tasks.** Within a template, instances differ in names, values and data, not in structure.
  Held-out splits use different templates, but they come from the same author and style. That is a real
  distribution shift, but a narrower one than "real-world repositories".
- **Small set sizes.** With 60-task held-out sets, the 95% CI on a pass rate is about ±12 points. Small differences
  are not detectable. See STATISTICAL_ANALYSIS.
- **One-shot actions.** The model cannot observe the effect of its action before it is scored (Track A).
- **Verifier isolation assumptions.** The token scheme assumes the agent cannot read the verifier parent's memory
  (`ptrace_scope ≥ 1`) and cannot escape the sandbox as root. A root escape would weaken it. The sandbox itself is
  the qualified Phase 3–5 bubblewrap path.
