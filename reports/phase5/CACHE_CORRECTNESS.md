# Execution-cache correctness and performance (Phase 5.10)

**Data**
- Adversarial suite: `results/phase5/cache_adversarial_p5.json`.
- 100-task benchmark: `results/phase5/cache_bench_p5.json`. The Phase 4 numbers in `results/qualification/cache_bench.json` are kept untouched.
- Scripts: `scripts/phase5/cache_adversarial_p5.py` and `scripts/phase5/cache_bench_p5.py`.

## Redesign (what changed and why)

The Phase 4 key was "the tree minus an ignore list, plus named env vars". It gave confirmed false hits (F-21).

The Phase 5 key is **computed at execution time** from:
- the dependency set: the live tree, or the declared files;
- argv, stdin and cwd;
- the **full effective environment**;
- the **executable identity** (path, size, mtime; for Python also the interpreter's own version, prefix and platform).

Dependency directories (`.git`, `.venv`, `node_modules`, `site-packages`) are fingerprinted by metadata (path, size, mode, mtime_ns). They are not ignored, and their contents are not hashed.

**Rules that override hit rate**
- Transient outcomes are never stored: timeout, signal, NTSTATUS crash, MemoryError.
- If the tree changed during the run, the result is not stored.
- Every read is digest-verified; a corrupt entry counts as a miss and is rebuilt.
- Archive restores are validated and transactional (SECURITY_REPAIR.md).
- DECLARED coverage requires an explicit `audited=True` on every entry point.
- Every SQLite statement runs under the store lock.

Code: `cache.py` went from 341 to 230 lines. The experiment-cache API, which had no users, and the separate `test()` path were removed.

## Adversarial suite: false hits

| case | cheapRL Phase 4 | cheapRL Phase 5 | independent cache |
|---|---|---|---|
| unchanged rerun | hit, correct | hit, correct | hit, correct |
| modified input file | miss | miss | miss |
| dependency inside an ignored dir | **FALSE HIT** | miss | miss |
| undeclared env var | **FALSE HIT** | miss | miss |
| interpreter change via PATH | (no probe) | miss | miss |
| new package in `.venv` | **FALSE HIT** | miss | miss |
| `node_modules` edit | **FALSE HIT** | miss | miss |
| verifier inside tree changed | miss | miss | miss |
| stale DependencySet object reused after an edit | — | miss (key recomputed at run time) | — |
| DECLARED coverage via `test()`, unaudited | bypass | **refused** | — |
| dependency outside the tree | FALSE HIT | FALSE HIT | FALSE HIT |
| nondeterministic command declared read-only | FALSE HIT | FALSE HIT | FALSE HIT |
| nondeterministic command declared NONDETERMINISTIC | miss | miss | miss |
| side effect on a hit | — | not stored; side effect reproduced | — |
| timeout reused | **yes** | no | — |
| MemoryError reused | **yes** | no | — |
| bit-flipped / truncated blobs | rejected | rejected (1 integrity rejection, correct stdout) | — |
| tar path traversal | blocked | blocked | — |
| 8 threads × 48 runs | 1–3 errors | **0 errors**, 0 wrong | — |
| 6 processes × 5 runs × 5 trials | — | **0 errors**, 0 wrong (after the store fix) | — |

**The two remaining false hits are outside the contract, and both designs share them:**
- **Outside-tree dependency:** the cache cannot see a file it was not told about. Callers must declare it, or not cache the operation.
- **Read-only lie:** the caller declared a nondeterministic command read-only.

Documented as limits, not fixed.

## 100-task benchmark (16 checks per task, rotating mode order)

| mode | correct tasks | wrong branch outcomes | wall Σ (s) | subprocesses | hit rate | speedup vs no cache (total / median task) |
|---|---|---|---|---|---|---|
| A no cache (Phase 5 run) | 100 | 0 | 669.1 | 1,600 | — | — |
| **C cheapRL Phase 5** | 100 | 0 | 250.5 | 500 | 0.688 | **2.67× / 2.61×** |
| D independent SQLite | 100 | 0 | 233.6 | 500 | 0.688 | 2.86× / 2.90× |
| *Phase 4 C repaired (historical)* | 100 | 0 | 208.7 | 500 | 0.688 | 3.05× / 2.82× |
| *Phase 4 B frozen (historical)* | 100 | 0 | 553.0 | 900 | 0.625 | 1.15× / 1.02× |

**Cache stats, Phase 5:** 1,100 hits, 500 misses, 500 stores, 0 refused, 0 transient, 0 side effects, 0 integrity rejections, 472 s of execution avoided, 16.3 s spent on lookups (about 10 ms per lookup).

## Verdict

- **Correctness: GO.** Zero wrong outcomes. Every Phase 4 false-hit class except the two out-of-contract ones is closed. No transient reuse. No concurrency errors.
- **Performance: regression, measured and accepted.** The security-correct key costs about 10 ms per lookup: full-environment hashing, the executable probe, and walking dependency-directory metadata.
  - Phase 5 is 2.67× faster than no cache, against 3.05× for the Phase 4 key with false hits.
  - It is **7% slower than the independent cache (D)**, which hashes the tree with no dependency-dir metadata walk and keeps the environment as one string.
  - Per the Phase 5 rule, correctness beats hit rate and speed. The D design is simpler and slightly faster, so converging on it is a recommended follow-up, not done here.
- The cache is a component of the benchmark engine. The GRPO trainer does not use it: reward execution uses the sandbox plus a per-process content-addressed memo (REWARD_EXECUTION.md).
