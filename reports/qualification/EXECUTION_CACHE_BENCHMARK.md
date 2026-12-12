# Execution-cache benchmark

**Data**
- Raw: `results/qualification/cache_bench.json` (per-task rows) and `results/qualification/cache_adversarial.json`.
- Reproduce with `python scripts/qualification/cache_bench.py 100` (about 27 min) and `python scripts/qualification/cache_adversarial.py`.

**Workload:** the 100-task, 16-branch fork benchmark (`cheaprl.benchmarks.tasks`). Every branch first re-verifies the shared root state, then runs its own check. Mode order rotates per task; one cold run.

## Results

| system | correct tasks | wrong branch outcomes | wall (sum) | speedup vs A | median task speedup | tasks faster than A | subprocesses | hit rate |
|---|---|---|---|---|---|---|---|---|
| A: no cache, each check executed exactly once | 100/100 | 0 | 636.5 s | 1.00 | – | – | 1,600 | – |
| B: frozen 90fd51a engine | 100/100 | 0 | 553.0 s | 1.15× | 1.02× | 56 | 900 | 62.5% |
| C: repaired 20377fb | 100/100 | 0 | 208.7 s | **3.05×** | 2.82× | **100** | 500 | 68.8% |
| D: independent content-addressed SQLite cache | 100/100 | 0 | 208.2 s | **3.06×** | 2.92× | **100** | 500 | 68.8% |

**Reproduced from Phase 3:**

| system | Phase 3 | this run |
|---|---|---|
| repaired | 2.64× | 3.05× |
| frozen | 1.14× | 1.15× |
| incorrect reuses | 0 | 0 |

The higher repaired speedup comes from this run's slower, memory-pressured host: subprocess start-up costs more, so avoiding subprocesses helps more.

**Accounting:**
- The repaired cache and the independent design avoid exactly the same 1,100 executions. 500 subprocesses are unavoidable: 100 root checks plus 400 distinct branch checks.
- D's full-tree hashing cost 2.66 s in total (5.3 ms per lookup). It has no ignore list and keys the full environment plus the interpreter identity, so it is *more* conservative than C, at no measurable cost on this workload.
- The frozen engine's waste is the double execution per miss and the separate build subprocess (900 vs 500).

**Break-even:** a hit saves one subprocess, about 0.4 s here. A lookup costs about 5 ms (hash plus SQLite). Caching pays off whenever the expected hit rate exceeds about 1.3%. On this workload it is 68.8%.

## Adversarial tests

See SECURITY_AUDIT.md §3 for the full table.

| test | C repaired | D independent |
|---|---|---|
| false hits, total | 4 of 11 scenarios | 2 of 11 |
| scenarios causing false hits | outside-tree dependency, ignored-dir dependency, undeclared env var, nondeterministic op declared read-only | outside-tree dependency; nondeterministic op declared read-only |
| corruption and truncation | rejected, re-executed | rejected |
| transient timeout | cached (F-19) | not cached |
| 8-thread concurrency | 0 wrong results; 1–3 exceptions (F-18) | – |
| tar path traversal on restore | vulnerable (F-01) | n/a |

**Qualification rule check.** The rule is "a single incorrect reuse in a supported deterministic workload must block qualification". On the supported workload there were **0** incorrect reuses in 1,100 hits for both caches. Every false hit above lies outside the repaired cache's declared coverage contract. Even so, two of them, F-21 (ignored `.venv` / `node_modules`) and an undeclared env var, are easy to hit in real Python repositories. So they are reported as HIGH, not dismissed.

## Verdict

- **Execution cache on supported workloads: GO.** 3.05×, with 0 incorrect reuse.
- **As a general-purpose cache: CONDITIONAL GO,** until F-01, F-18, F-19 and F-21 are fixed.
- **The independent design matches the speed with fewer false hits.** Adopting its keying (no ignore list, full env, interpreter identity, no caching of timeouts) costs nothing measurable.
