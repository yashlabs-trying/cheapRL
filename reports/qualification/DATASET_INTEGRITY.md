# Dataset integrity

**Manifests:**
- `results/qualification/sealed_manifest.json`: 30 sealed tasks, with hashes and a validation record.
- `results/qualification/dataset_manifest.json`: 120 train and 20 dev tasks, with the leakage audit, seeds and generator/verifier hashes.

**Definitions:**
- `scripts/qualification/sealed_tasks.py`: hand-written sealed tasks, hidden tests and reference solutions.
- `scripts/qualification/train_tasks.py`: procedural train/dev generators.

## Sealed set: 30 executable free-text tasks

| family | ids | answer form | hidden test |
|---|---|---|---|
| Code generation (5) | gen-01..05: topological build order, price cleaning, quoted record parser, state-machine validator, interval merge | Python function | executes the function on 3–8 cases, including edge cases and an input-mutation check |
| Code repair (5) | rep-01..05: off-by-one tail, wallet guard, stale cache invalidation, DFS post-order, boolean precedence | corrected Python | behavioural tests; the buggy original (echoed prompt) fails |
| Dependency reasoning (5) | dep-01..05: service start order, version constraint solving, cycle detection, staged pipeline, minimum-cost cover | free text / JSON | constraint checker (any valid answer passes, not one string) |
| Configuration (5) | cfg-01..05: JSON syntax repair, rule clamping, port conflicts, flat→nested, schema migration | JSON | parsed and compared semantically |
| SQL / data (5) | sql-01..05: aggregate, LEFT JOIN fix, split migration, transaction, HAVING/WHERE fix | SQL | executed against SQLite with hidden data |
| Out-of-distribution (5) | ood-01..05: semantic version compare, alternative-requirement install, tool-schema action plan, constraint scheduling, **impossible assignment (abstain)** | mixed | checker; ood-05 passes only on the exact word `IMPOSSIBLE` (correct abstention) |

**Answer contract (fixed, all tasks):** if the answer contains a fenced block, its body is used; otherwise the whole answer, stripped. There is no multiple choice, no letter, and no fallback answer. A well-formatted wrong answer fails.

**Validation:** every test ran in the bwrap sandbox, `results/qualification/sealed_manifest.json` → `validation`.
- The reference solution passes: 30/30.
- An empty answer fails: 30/30.
- A prompt echo fails: 30/30. For repair tasks this means returning the buggy original code.
- `IMPOSSIBLE` fails on 29/29 non-abstention tasks and passes only on ood-05.

**Frozen identity:** `set_sha256 = 185859cb25ca8055f196120ce001f2ac97eafcdbe861811b749e6ce78cafada0`, computed over prompts and tests. Per-task prompt, test and solution SHA-256 hashes are in the manifest.

## Train (120) and dev (20)

- **Generators:** 9 procedural generators covering 5 families: deps (topological order, cycle), config (JSON repair, clamp, nesting), SQL (aggregate with SUM/MAX/MIN, HAVING-fix), codegen (4 templates), repair (3 templates).
- **Seeds:** train 101, dev 202.
- **Out-of-distribution:** OOD stays out of train and dev by design.
- **Family counts:**
  - Train: codegen 28, deps 26, config 25, repair 35, SQL 6.
  - Dev: codegen 2, deps 6, config 6, repair 6.
  - SQL is under-represented because the SQL generators have few distinct prompt templates. Recorded, not hidden.
- **Validation:** every task's reference solution passes in the sandbox and every empty answer fails (0 invalid).

## Defects found and fixed before freezing

The leakage audit caught these; all were fixed before the manifest was frozen.

1. **Abstention template leak.** The first version had an abstention generator (crates into bins) structurally identical to sealed ood-05 (tasks to workers). It made 3 exact solution overlaps with the sealed set. Removed from train and dev.
2. **Train/dev duplication.** Dev duplicated 8 train prompts. Dev is now built excluding every train prompt.
3. **Degenerate SQL instance.** One SQL-fix instance had an empty expected result, so an empty answer passed. Generators now resample until the expected result is non-empty.

## Leakage audit (final)

| pair | exact prompt overlap | exact solution overlap | max 8-gram Jaccard (prompt) |
|---|---|---|---|
| train vs sealed | 0 | 0 | 0.277 (train-015 vs dep-03, both "imports … exactly one cycle"; different modules and graph) |
| dev vs sealed | 0 | 0 | 0.277 |
| train vs dev | 0 | 0 | 0.871 (same template, different parameters; dev is in-distribution by design) |

- **Shared template family:** the cycle-detection template is shared in form with sealed dep-03. The shared skill is intended; the instance (names, graph, answer) differs.
- **Sealed answers in training:** no sealed solution string appears anywhere in train or dev.

## Rules enforced

- **No tuning on sealed outcomes:** sealed outcomes are never used to tune anything. The learning protocol reads only train rewards and dev metrics; the sealed set is scored once per finished run.
- **Shaped rewards:** if used at all, a shaped (partial-credit) reward is evaluated only on dev. Training reward is binary hidden-test success.
- **Verifier identity:** `verifier_sha256` in the dataset manifest is the SHA-256 of the shared answer-extraction prelude. Changing the prelude changes every task's `test_sha256`.
