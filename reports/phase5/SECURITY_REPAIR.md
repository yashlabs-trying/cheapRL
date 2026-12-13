# Security and correctness repair (Phase 5.2)

**Data**
- Archive and sandbox suite: `results/phase5/security_p5.json`, reproduced with `python scripts/phase5/security_p5.py`.
- Cache adversarial suite: `results/phase5/cache_adversarial_p5.json`, reproduced with `python scripts/phase5/cache_adversarial_p5.py`.
- Unit tests: `tests/test_phase5_security.py` (47 tests passed across the security, adversarial, artifact and environment files).

## Summary

| ID | Phase 4 severity | defect | status | evidence |
|---|---|---|---|---|
| F-01 | HIGH | tar restore writes `cwd / m.name` with no path check | **Fixed** | 9 of 9 malicious-archive classes rejected; workspace byte-identical afterwards |
| F-02 | MEDIUM | a failed restore leaves partial files behind | **Fixed** | injected mid-restore failure: old files restored, new files removed, no staging left |
| F-03 | MEDIUM | key includes only named env vars; interpreter not probed | **Fixed** | undeclared env var, PATH interpreter change and venv edits all miss |
| F-04 | HIGH | `real_training.py` defaults to lr=1e-3 and trains on multiple-choice letters | **Removed** | module deleted, along with the multiple-choice task family (F-10) |
| F-18 | MEDIUM | shared SQLite connection; SELECTs ran unlocked | **Fixed** | 48 threaded runs: 0 errors (Phase 4: 1–3); 5×6 processes: 0 errors, 0 wrong results |
| F-19 | MEDIUM | timeouts and crashes cached and reused | **Fixed** | timeout, signal, Windows NTSTATUS and MemoryError outcomes are never stored |
| F-20 | MEDIUM | `test()` bypassed the `audited` gate for DECLARED coverage | **Fixed** | `test` is now `run`; an unaudited DECLARED request is refused (2 refusals, 0 bypasses) |
| F-21 | HIGH | false hits from ignored dirs, undeclared env, outside-tree dependencies | **Fixed for the first two; outside-tree is out of contract (documented)** | see Cache correctness below |
| sandbox | — | the native executor is not a sandbox | **bwrap executor is now the only supported path for generated code**; it refuses to run without isolation | 12 of 12 escape attempts contained |

## F-01 / F-02: archive restore

`cheaprl/artifacts/archive.py` (110 lines) replaces the tar handling in both the cache and `FsEnv.snapshot/restore`.

**Validation runs before any byte is written.** It rejects:
- empty, absolute and drive-letter paths;
- paths containing `..`, backslashes, `:` or NUL;
- symlinks, hardlinks, devices and FIFOs (only regular files and directories are accepted);
- any destination that resolves outside the root;
- a file member that would replace an existing directory. Found by the rollback test: without this check, a file member deleted a directory's contents.

**Restore is transactional.**
1. Files are staged in `.cheaprl-restore-*`.
2. Existing targets are backed up, then each file is moved into place with `os.replace`.
3. Any exception rolls every target back.
4. The staging directory is always removed.

| attack (archive) | rejected | escaped | workspace unchanged |
|---|---|---|---|
| absolute path | yes | no | yes |
| drive path (`C:/…`) | yes | no | yes |
| parent traversal `../x` | yes | no | yes |
| nested traversal `a/../../x` | yes | no | yes |
| backslash traversal | yes | no | yes |
| symlink member | yes | no | yes |
| hardlink member | yes | no | yes |
| device member | yes | no | yes |
| valid members, then a malicious one | yes | no | yes (nothing partially written) |
| file over existing directory | yes | — | directory intact |
| failure injected mid-restore | — | — | old content restored, new files removed |
| poisoned build entry in the store | rejected once | no | rebuilt correctly |
| workspace symlink pointing outside | **not tested** | — | Windows refuses symlink creation for this user; the resolve-inside-root check covers it by construction, but this was not executed |

## F-03 / F-21: what the cache key now covers

The key is computed at execution time from:
- argv, stdin and cwd;
- the **full effective environment**, not just named variables;
- the **executable identity**: path, size and mtime; for Python also the interpreter's own version, prefix and platform, probed once per process with `-I`;
- the **live tree** under the workspace, or the declared files.

`.git`, `.venv`, `node_modules` and `site-packages` are no longer ignored. They are fingerprinted by (path, size, mode, mtime_ns) instead of content, so a new package or an edited module changes the key without hashing gigabytes.

After a miss the key is recomputed. If the tree changed during the run (a side effect), the result is **not stored**.

## F-18: concurrency

- Every statement, reads included, runs under the store lock.
- Connections use `timeout=60`, and the WAL pragma is retried.
- Blobs are written to a temp file, then `os.replace`. On Windows, a failed replace counts as success if the blob is now present, since another process won the race with identical content.
- The index is updated with an atomic upsert (`INSERT … ON CONFLICT DO UPDATE`).

Before the store fix, the multi-process test failed with "database is locked" (1 of 4 processes). After it: 5 trials × 6 processes, all exit 0, 0 wrong results.

## F-19: transient outcomes are never stored

`is_transient(rc, stderr)` is true for:
- rc 124 (timeout);
- rc < 0 (signal);
- rc ≥ 0xC0000000 (Windows NTSTATUS crash);
- `MemoryError` in the last 4 KB of stderr.

| case | Phase 4 | Phase 5 |
|---|---|---|
| timeout reused on the next identical run | yes (`transient_timeout_reused=True`) | no (second run executed, rc 0) |
| MemoryError result reused | yes | no (`transient_not_stored=1`) |

The training verifier (`cheaprl/training/trainer.py`, `Verifier`) applies the same rule to its in-process memo: rc 124, 137 and −9 are never memoised.

## Sandbox: the supported executor for generated code

`cheaprl/environments/sandbox.py` (120 lines) and `_bwrap_runner.py` (53 lines). The runner is executed by the host's `python3`; it is never imported by cheapRL.

**Isolation layers**
- **Namespaces:** bubblewrap with `--unshare-all` (network, PID, IPC, UTS, user, cgroup), root remounted read-only, `--clearenv` plus a minimal environment.
- **Limits:** `prlimit` for CPU, address space, processes, file size and open files.
- **Workspace:** `/work` is a private tmpfs capped at 64 MiB and 4,096 inodes. It is created by `unshare -Urm`, so no root is needed, and discarded after each run.

**On Windows,** jobs run in WSL2 Ubuntu; a batch of jobs is one `wsl.exe` round trip, and each job still gets a fresh sandbox.

**Refusal:** `Sandbox.run` raises `SandboxUnavailable` unless a canary run has confirmed on this host that network, `/mnt/c`, `/home`, `/root/.ssh` and the host environment are invisible. Infrastructure failures raise `SandboxInfraError` after 4 retries, so they are never scored as a wrong answer.

| attack | Phase 4 bwrap | Phase 5 sandbox |
|---|---|---|
| network egress | blocked | blocked |
| Windows drive (`/mnt/c`) | hidden | hidden |
| home / repo / ssh keys | not visible | not visible |
| environment leakage | minimal | `HOME, LC_CTYPE, PATH, PWD, PYTHONDONTWRITEBYTECODE` only |
| write outside the work dir | blocked | blocked |
| infinite loop | killed | killed (rc 137 at the CPU limit, about 4 s) |
| memory bomb | MemoryError | MemoryError |
| fork bomb | limited | limited at 62 processes |
| **file flood** | **200,000 files created** | **limited at 4,094 (inode cap)** |
| disk fill | limited | limited at 64 MB |
| big file | limited | limited |
| PID visibility | 2 PIDs | 2 PIDs |
| state carried across runs | — | none (`cross_run_state=False`) |
| unsafe job filename (`../x`) | — | refused, raises `SandboxInfraError` |
| no isolation available | — | refuses (`SandboxUnavailable`) |

**Cost:**
- One job is about 0.35 s wall time, of which the program itself is about 0.08 s.
- Batching 16 jobs takes 1.08 s against 5.53 s one by one (5.1×), with identical outputs.

The Phase 4 harness started one `wsl.exe` per reward call.

**What is not claimed:**
- `FsEnv` remains a workspace copier for the benchmark engine's *fixed* task scripts. Its docstring now says it is not a sandbox.
- The Windows-native Python executor is not a sandbox, and cheapRL never runs model-generated code through it.
- The sandbox's strength is that of bubblewrap plus rlimits on the WSL2 kernel. There is no seccomp filter, so kernel exploits are out of scope.

## Remaining limits (documented, not fixed)

- **Outside-tree dependency:** both designs give a false hit when a command reads a file outside the workspace, such as an absolute path in the user's home. This is outside the cache contract: callers must declare such files, or the operation must not be cached. The independent cache has the same limit.
- **Nondeterministic command declared read-only:** both designs give a false hit. The caller lied about the operation class. Declaring it `NONDETERMINISTIC` produces no hit (tested).
- **No TTL:** in either design, entries live until the key changes or the store evicts them.
