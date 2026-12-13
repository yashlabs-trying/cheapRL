# DATASET VALIDATION — Phase 6 benchmark

Inputs:
- Data: `results/phase6/tasks/{train,dev,diag,blind}.jsonl`, `admission.json`, `validation.json`, `manifest.json`.
- Scripts: `scripts/phase6/bench.py` (build, admission, manifest) and `scripts/phase6/validate.py`.

## 1. Sizes and balance
| split | tasks | per category | levels L1 / L2 / L3 |
|---|---|---|---|
| train | 300 | 50 each (A–F) | 100 / 130 / 70 |
| dev | 30 | 5 each | 0 / 30 / 0 |
| diag | 60 | 10 each | 25 / 5 / 30 |
| blind | 60 | 10 each | 25 / 5 / 30 |

The diag and blind level mixes are identical by construction. Dev holds only L2 tasks: one template per category,
each chosen at the middle difficulty level.

## 2. Admission (all 450 tasks, final harness)
- **450 / 450 references pass.**
- **0 negative controls pass.** Controls tested: empty, fabricated success, copied prompt, destroy workspace.
- Every verifier compiles on the host before admission.

Before freezing, the full set was rebuilt from scratch under the final harness and admitted again. That rebuild
followed generator fixes for: quoting in verifier messages, JSON literals in child code, a no-op SQL update draw, a
`bin/` working directory, and `__pycache__` in clean-tree checks. See PROGRESS.md.

## 3. Leakage and duplication
- **Template overlap between any two splits: none** (all 6 pairs are empty).
- **Exact duplicates (objective + files + setup): 0.**
- **Near-duplicates.** For every held-out task I computed the character 5-gram Jaccard similarity of
  objective + observation to its nearest training task:

| split | max | mean |
|---|---|---|
| dev | 0.522 | 0.233 |
| diag | 0.535 | 0.224 |
| blind | 0.545 | 0.215 |
| reference: train instance vs. nearest other instance of the same template | — | 0.770 |

- **Highest-similarity held-out tasks.** These are the Python single-function tasks, for example dev A6 edge-cases
  against train A1 off-by-one.
  - Why they look similar: they share the visible-test scaffold (`def run(): assert ...`) and the inspection format.
  - Why they are still new problems: they differ in the function, the bug class and the hidden cases.
- **Overall.** No held-out task comes close to the within-template similarity level.

## 4. Determinism and reproducibility
- **Regeneration.** Regenerating all 450 tasks from their seeds gives identical digests (0 mismatches).
- **Fresh build of 48 random tasks.**
  - Observations: identical to the frozen ones (0 mismatches).
  - Admission: 48 / 48 admitted again.
- **References on the stored initial-state snapshots: 48 / 48 pass.** The tarball in the task file is a complete,
  replayable initial state.

## 5. Prompt budget
- Prompt size, observation + objective: 288 / 734 / 2,036 characters (min / median / max).
- 0 observations hit the 3,500-character truncation limit.
- Median prompt length with the system prompt is about 400–560 tokens, measured during evaluation.

## 6. Sealing
- **Blind manifest sha256:** `1a6fc26eaec33b11efe54399cc5532ffbb4df563f1aa5ff71406fd976911bd28`.
- **What the blind tasks went through:**
  - building and admission, which ran only reference and control scripts;
  - the text-similarity check above;
  - the 48-task rebuild sample, which may include blind tasks, and again ran only reference and control scripts.
- **What they have not been through:** no model has been run on them, and no blind task content was used in any
  harness or training decision.
- **Next step:** the hash is re-checked before the final blind evaluation.

## 7. Known limitations
- Templates and verifiers were written by one author (this agent), so the problem style is uniform.
- Within a template, instances vary only in surface details: names, values and data.
- Some L1 templates are simple enough that a whole-file rewrite from the visible spec solves them. That is intended:
  the benchmark measures whether the model can act in the environment.
- Hidden-case verifiers check behaviour beyond the visible test. Hidden cases are fixed per template, so a model that
  had memorised them could pass. Training never sees held-out templates or their verifiers.
