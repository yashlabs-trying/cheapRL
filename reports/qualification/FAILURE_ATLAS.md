# Failure atlas: every failure met during qualification, with its resolution

| # | where | failure | root cause | resolution | status |
|---|---|---|---|---|---|
| 1 | math_qual, tree path | `ValueError: attn_implementation cheaprl_tree not supported` | `packed_grpo_loss(mode="tree")` needs a prior `tree_attention.register()` | Harness registers it explicitly. Recorded as audit F-05. | open (code) |
| 2 | math_qual, TRL | `AttributeError: current_gradient_accumulation_steps` | Set only inside `Trainer.train()` | Harness sets it to 1 (equals the configured value). | resolved (harness) |
| 3 | math_qual, TRL | GRPOConfig rejects `num_generations < 2` | TRL validation | Probe uses G=2. | resolved |
| 4 | math_qual, TRL with β>0 | `OSError: Repo id must use alphanumeric chars` | GRPOTrainer loads a reference model from `config._name_or_path` (empty for an in-memory model) | Harness saves the tiny model to a temp dir and points `_name_or_path` at it. | resolved |
| 5 | math_qual, TRL | ~1e-6 loss/gradient gap vs the fp64 reference | TRL always computes per-token log-probs in fp32 | Classified as precision; TRL judged at predeclared fp32 tolerances. | explained |
| 6 | math_qual, TRL with β>0 | gradient rel 4.4e-3 vs reference | TRL default `use_bias_correction_kl=True` (k3 × ratio) | Different algorithm; matched run uses `False` and passes. | explained |
| 7 | vLLM install | wheel 404 for `manylinux_2_34` | Release asset is `manylinux_2_39` | Installed the listed asset. | resolved |
| 8 | sandbox v1 | write to `/etc_x` succeeded | bwrap's tmpfs root was writable (sandbox-local, never on host) | `--remount-ro /`. Re-tested: refused. | fixed |
| 9 | sandbox v1 | 200k files / unbounded disk in workdir | Workdir was a bind of a host temp dir | `/work` is now a 64 MiB tmpfs (disk-fill stops at 64 MiB). Inode count still uncapped (bounded by the CPU limit). | partial |
| 10 | dataset v1 | 3 exact solution overlaps with the sealed set | Abstention template duplicated sealed ood-05 | Removed OOD generators from train/dev. | fixed |
| 11 | dataset v1 | 8 dev prompts duplicated train | Independent seeds, small template space | Dev excludes all train prompts. | fixed |
| 12 | dataset v1 | empty answer passed train-006 | SQL instance with empty expected result | Generators resample until the expected result is non-empty. | fixed |
| 13 | cache adversarial v1 | spurious "no false hit" on an outside-tree dependency | Stale `.pyc` (same size and mtime second) masked the change in the ground truth too | `PYTHONDONTWRITEBYTECODE=1` for all runs. | fixed (harness) |
| 14 | cache concurrency | `sqlite3.InterfaceError`, `IndexError` under 8 threads | Unlocked reads on a shared SQLite connection (F-18) | Not fixed (audit-first). | open (code) |
| 15 | cache | timeout result reused | rc 124 cached (F-19) | Not fixed. | open (code) |
| 16 | cache | tar `../` member written outside the workspace | No path validation in `_restore_tar` (F-01) | Not fixed. | open (code, security) |
| 17 | KV sweep | full matrix projected at >2 h on this CPU (one config per process, cold + warm) | Time budget | Matrix trimmed to 8 configs (dropped N=1, P=1024, N=8/S=128); reference runs on 2 configs. All completed rows kept. | scoped |
| 18 | host | only 1–3.7 GB RAM free during runs (other user applications) | Environment | Each benchmark records `sys_avail_mb`; attention memory runs predict and skip OOM. | recorded |
| 19 | cache adversarial | `interpreter_change_via_PATH` cannot fail on Windows | `CreateProcess` resolves `python` from the parent PATH, not the child env | Reported as untestable on this OS (no false hit possible). | N/A |
| 20 | eval_tasks / sandbox | **Infrastructure failures scored as wrong answers.** Sealed baseline was 1/30 before rescoring and 3/30 after; dev was 0/20 before and 6/20 after (all 6 correct answers had been lost). | `sandbox.run` returned rc −1 on a WSL runner failure, likely under memory pressure while the model was resident. The caller treated it as a failed test: a silent skip. | `sandbox.run` retries 4× with backoff, reinstalls the runner, logs to `sandbox_infra_errors.jsonl`, and raises `SandboxInfraError` instead of returning a score. All saved answers were re-verified (`rescore.py`, `*.rescored.*`). Every training run started after the fix. | fixed |
| 21 | vLLM | `ImportError: libnuma.so.1`; `_C.init_cpu_memory_env` missing | System library absent in WSL; sudo needs a password | Official Ubuntu `libnuma1` fetched with `apt-get download` into a user dir, added to `LD_LIBRARY_PATH` (no root, no system install) | resolved |
| 22 | vllm_qual.py | `AttributeError: 'dict' object has no attribute 'prompt_token_ids'` | `TokensPrompt` is a TypedDict | Index the dict; rerun | fixed (harness) |
