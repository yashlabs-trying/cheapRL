# Cache profitability (problem 4)

## Raw data and reproduction

| What | Raw data | Reproduce |
|---|---|---|
| Per-operation cost profile | `results/repair/cache_profile.json` | `python scripts/repair/cache_profile.py` |
| 100-task interleaved benchmark | `results/repair/interleaved_repaired.json` (log: `interleaved_repaired.log`) | `cd scripts/repair && python interleaved_repaired.py 100` |

## Root cause: why cheap tasks ran at 0.91–0.95×

Expected cost per check with the cache: **L + H·R + (1−H)·(C + W)**.
- L is lookup and key cost.
- R is restore cost.
- C is execution cost.
- W is the write cost on a miss.
- H is the hit rate.

The profile (`cache_profile.json`) measured three defects in the frozen engine. Together they made C and W much larger than necessary:

1. **Double execution on every miss.**
   - `BenchEngine._run_cached` called `cache.test(...)`, which runs `check.py`. On a miss it then ignored the captured stdout and called `run_check` again.
   - In the cheap tier this meant 60 actual check subprocesses for 30 counted ones. Every miss paid C twice.
2. **A redundant build subprocess.**
   - Every check was preceded by a `py_compile` subprocess (480–555 ms on this host). Running `check.py` compiles anyway.
   - For interpreted Python this was pure overhead, cached or not.
3. **Durable writes.**
   - `ArtifactStore.put` called fsync per object (28–33 ms per put). A cached test result is a reproducible derivative and can always be recomputed.
   - Durability buys nothing here, while digest verification on read is what guards correctness.

Smaller costs were measured and are not worth engineering:
- Hashing: 6–10 ms per call, under 2%.
- Lookup `get`: 6–11 ms.
- Workspace clone: about 12 ms.

## Repairs (`BenchEngine(repaired=True)`)

- **One execution per miss:** the miss payload is parsed from the stdout `cache.test` already captured. Covered by `tests/test_repair_regressions.py`, which asserts `subprocesses == 5` and correctness.
- **No separate build step** for interpreted Python checks.
- **`ArtifactStore(durable=False)`** for the cache store:
  - No fsync, and SQLite `synchronous=NORMAL`.
  - Every read is still digest-verified.
  - A corrupted object is rejected and recomputed. Tested: the non-durable store rejects corruption.

## Results: 100 tasks, interleaved, mode order rotated per task

| mode | correct | wrong branch outcomes | integrity rejections | wall sum (s) | total speedup | median task speedup | tasks faster than independent |
|---|---|---|---|---|---|---|---|
| independent (no reuse) | 100/100 | 0 | 0 | 638.1 | 1.00 | — | — |
| frozen cache (90fd51a) | 100/100 | 0 | 0 | 558.7 | 1.14× | 1.03× | 60/100 |
| repaired cache | 100/100 | 0 | 0 | 241.3 | **2.64×** | **2.66×** | **98/100** |
| repaired + trajectory tree | 100/100 | 0 | 0 | 238.2 | 2.68× | 2.53× | 99/100 |

Mean speedup by task-cost tercile (independent mean wall in brackets):

| tercile | frozen cache | repaired cache |
|---|---|---|
| cheap (3.9 s) | **0.95×** (reproduces the problem) | **2.37×** |
| middle (5.5 s) | 1.11× | 2.71× |
| expensive (9.7 s) | 1.52× | 3.57× |

Other measured effects:
- **Subprocesses:** independent 1600; frozen 879 counted, and the double runs on misses were not counted; repaired 488.
- **Bookkeeping time:** 37.2 s frozen vs 11.7 s repaired.

## Feature decisions

**Cost-aware admission: REMOVED.**
- I implemented a per-operation bypass for operations cheaper than 2× the measured bookkeeping cost, and ran it in the 100-task benchmark.
- It fired **0 times**. Every subprocess operation on this host costs at least 0.5 s against about 20–60 ms of bookkeeping, so caching always pays once the three defects are fixed.
- Per the feature-elimination rule, it was deleted from `cache.py`, `runner.py` and the tests. The cache-path code is otherwise unchanged; only a bookkeeping-time stat remains (+7 lines in `cache.py`).

**Persistent warm workers: REJECTED.**
- Windows has no `fork`.
- Resetting interpreter state safely between untrusted checks is itself a correctness risk.
- After the repairs, the cache already wins on 98/100 tasks.

**Incremental hashing: DEFERRED.** It is under 2% of per-call cost.

## Verdict

**Problem 4: FIXED (on this host).**
- The losses were caused by engine defects, not by caching being inherently unprofitable.
- With the repairs, the cache is faster on 98/100 tasks, including the cheap tier (0.95× → 2.37×).
- Correctness is unchanged: 100/100 correct and zero invalid reuse.

These are CPU and Windows measurements; on Linux, process start and fsync costs differ.
