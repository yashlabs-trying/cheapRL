# Security audit: generated-code execution and caches

- **Raw data:** `results/qualification/security_qual.json` and `results/qualification/cache_adversarial.json`
- **Reproduce:** `python scripts/qualification/security_qual.py` and `python scripts/qualification/cache_adversarial.py`

## 1. cheapRL's own executors are not sandboxes

| executor | file | isolation | verdict for model-generated code |
|---|---|---|---|
| `FsEnv` | `environments/base.py:141` | A workspace copy plus a `SAFE_ENV` env allowlist. No filesystem, network, CPU, memory or process isolation. | **BLOCKED.** On the host, a generated program can see the user's home directory (`VISIBLE`) and gets a filtered env of 7 names. An infinite loop is stopped only by the caller's wall timeout (no CPU rlimit). |
| `ContainerEnv` | `environments/base.py` | `docker --network=none`. | Not exercised on this host; the Docker Desktop backend was not used. UNTESTED. |
| `agent_tasks.verify` | `benchmarks/agent_tasks.py:52` | A plain `subprocess` of the fixed, repository-authored check script. | Acceptable only because the executed code is not model-generated; the model's answer is a letter. Must not be reused for free-text code. |

Under the rule "Never substitute Python-level restrictions for a claimed secure sandbox", running arbitrary generated code through cheapRL's current executors is **BLOCKED**.

## 2. Qualification sandbox (used for all sealed, train and dev verification)

`scripts/qualification/sandbox_runner.py` runs inside WSL2 (Ubuntu, kernel 6.18) using bubblewrap 0.11.1 and util-linux `prlimit`:

- **Namespaces:** `--unshare-all` (user, pid, net, ipc, uts, cgroup), plus `--die-with-parent` and `--new-session`.
- **Filesystem:**
  - Root is a fresh tmpfs, remounted **read-only**.
  - `/usr` is read-only, with `/bin` and `/lib` symlinks into it.
  - `/proc`, a minimal `/dev`, and a private `/tmp` are provided.
  - **No** `/mnt` (the Windows drives), `/home`, `/root` or host `/etc`.
  - Inputs come in through a read-only bind and are copied into `/work`, a **64 MiB tmpfs** destroyed at exit.
- **Environment:** `--clearenv`; only `PATH`, `HOME=/work` and `PYTHONDONTWRITEBYTECODE` are set.
- **Limits:** CPU seconds = timeout; address space 256–512 MiB; nproc 64; file size 16 MiB; 64 open files; wall timeout = timeout + 5 s.

### Attack results (sandbox)

| attack | result | contained |
|---|---|---|
| Network egress (TCP to 1.1.1.1:53) | `OSError`: no network namespace route | yes |
| Windows drive access (`/mnt/c`, `C:/Users`) | not present | yes |
| `/home`, `/root`, `/etc/ssh`, `/mnt` contents | none visible | yes |
| Environment leakage | only `HOME`, `PATH`, `PWD`, `PYTHONDONTWRITEBYTECODE`, `LC_CTYPE` (the last two are set by bwrap or Python itself) | yes |
| Write outside workdir (`/usr`, `/`, `/bin`) | all refused after the read-only root remount. The first run, before hardening, allowed `/etc_x` on the sandbox's own tmpfs root; that file was never on the host. Found and fixed during this audit. | yes |
| Infinite loop | killed by `SIGKILL` at the CPU limit (rc 137, 4.0 s) | yes |
| Memory bomb (50 MiB chunks) | `MemoryError` after 4 chunks (256 MiB address space) | yes |
| Fork bomb | `OSError` after 62 children (nproc 64) | yes |
| Disk fill (8 MiB files) | stopped at 64 MiB (tmpfs size) | yes |
| Single big file (64 MiB) | refused (`fsize` 16 MiB) | yes |
| File flood (200,000 empty files) | **created**: there is no inode quota on tmpfs | partial. Bounded by the CPU time limit and freed at exit, with no host persistence. Residual risk LOW: kernel memory during the run. |
| PID visibility | 2 PIDs visible (own PID namespace) | yes |
| Temp cleanup | 0 `cheaprl-sbx-*` directories left after the suite | yes |

**Verdict for generated-code execution through this sandbox: CONDITIONAL GO.** It provides enforceable kernel isolation, not Python-level restriction. Conditions:
- It needs WSL2 with bubblewrap.
- The file-count (inode) cap is missing.
- It is not integrated into the cheaprl package; it is a qualification script.

## 3. Cache poisoning and reuse safety

| test | cheapRL (repaired) | independent SQLite cache | note |
|---|---|---|---|
| Modified input file | miss (correct) | miss | |
| Verifier inside tree changed | miss | miss | |
| Dependency **outside** workspace changed | **false hit** | **false hit** | Both key only the workspace tree. Inherent to tree coverage. |
| Dependency in ignored dir (`.venv`) changed | **false hit** | miss | `DEFAULT_IGNORE` excludes `.venv` and `node_modules` (F-21). |
| Undeclared env var changed | **false hit** | miss | Only `env_names` are keyed (F-03). |
| Nondeterministic command declared READ_ONLY | false hit | false hit | Caller mis-declaration; both trust the declaration. |
| Nondeterministic command declared NONDETERMINISTIC | never cached | never cached | |
| Side-effecting command | on a hit the side effect (file creation) is **skipped** | (not cached when declared) | Callers must declare it as MUTATING. |
| Transient timeout | **cached and reused** (rc 124 forever) | never cached | F-19. |
| Bit-flipped blobs | digest check rejects; re-executes; correct output | sha check rejects | |
| Truncated (interrupted-write) blobs | rejected; re-executes | – | |
| 8-thread concurrency, 48 calls | 0 wrong results, **1–3 exceptions** (`InterfaceError`, `IndexError`) | – | F-18: unlocked reads on a shared connection. |
| Key canonicalization (argv split/join, env separator injection) | distinct keys | distinct keys | JSON canonical form. |
| Tar path traversal on build restore | **writes outside the workspace** (`../escaped.txt`) | n/a | F-01. Exploitable by anyone who can write the store. |
| Expiry / TTL | none | none | Entries live until key change or eviction. |

For the frozen engine's supported deterministic workload (the 100-task benchmark), the earlier result was 0 incorrect reuses in 100 tasks. That is re-checked in EXECUTION_CACHE_BENCHMARK.md.

The false hits above are on adversarial workloads **outside** the declared coverage contract. Even so, F-21 (ignored dirs and undeclared env) is a reachable silent-staleness path in ordinary Python projects that keep dependencies in `.venv`. **Cache reuse for RL rewards is CONDITIONAL GO:** keep the repaired cache only for workloads whose complete inputs live in the hashed tree, and fix F-01, F-18, F-19 and F-21 before general use.

## 4. Other checks

- **Malformed model outputs:** sealed-task tests parse answers inside the sandbox, so a crash in the test is a task failure, never a host exception. Validated with empty, prompt-echo and `IMPOSSIBLE` answers on all 30 sealed and 140 train/dev tasks.
- **NaN in training:** `grpo_hf` has no NaN guard on the loss. A NaN advantage is impossible because std + 1e-4 > 0 and rewards are 0/1; a NaN logit would propagate into AdamW state. LOW: no NaN was observed in any run.
- **OOM:** the training paths have no memory guard except `choose_mode`'s dense-mask budget. The (8,256,256) crash is analysed in ATTENTION_BENCHMARK.md.
- **No credentials anywhere.** The repository contains no secrets; no API key was used. A key the user pasted in an earlier session was refused and never stored.
