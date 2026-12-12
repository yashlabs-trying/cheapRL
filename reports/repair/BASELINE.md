# Repair Baseline

## Frozen reference

| Item | Value |
|---|---|
| Repository | https://github.com/yashlabs-trying/cheapRL |
| Frozen commit | `90fd51a` (`main`), cloned fresh into `cheapRL/`. That checkout is never modified. |
| Repair worktree | `cheapRL-repair/`, branch `repair/learning-and-runtime`, branched from `90fd51a` |
| Working tree at start | clean, with no uncommitted user changes. The local folder was empty, so the repo was cloned. |

## Environment (detected, not assumed)

| Item | Value |
|---|---|
| CPU | 11th Gen Intel Core i5-1155G7 @ 2.50 GHz, 4 cores / 8 threads |
| RAM | 15.7 GB |
| OS | Windows 11 Home (10.0.26300). WSL2 Ubuntu is installed but stopped and was not used. |
| GPU | Intel integrated graphics. `torch.xpu` is unavailable, there is no CUDA, and no MPS (this is not the Apple machine). |
| Python | 3.13.15 |
| PyTorch | 2.14.0+cpu (MKLDNN available), 4 intra-op threads |
| Transformers | 5.17.0 (default attention `sdpa`) |
| numpy / pytest / psutil | 2.5.3 / 9.1.1 / 7.2.2 |
| C/C++ compiler | none found (`cl`, `gcc`, `clang` all missing), so `torch.compile`/inductor and compiled FlexAttention are unavailable |
| Model | `Qwen/Qwen2.5-0.5B-Instruct`, snapshot `7ae557604adf67be50417f59c2c2f167def9a775`, already cached locally with no download. Run in fp32 on CPU. |
| Paid compute | $0 |

## Baseline reproduction

| Check | Result |
|---|---|
| Existing test suite | **55 passed**, 4 m 19 s wall (`python -m pytest -q`) |
| RL collapse | reproduced. See `RL_FAILURE_ROOT_CAUSE.md` and `results/repair/rl_collapse_diag.json`. |
| Scheduler no-gain | reproduced. FCFS and affinity are identical in every regime tried, including under eviction (`SCHEDULER_QUALIFICATION.md`). |
| Cache cheap-task loss | re-profiled in `CACHE_PROFITABILITY.md` |
| KV copy-on-append | re-measured in `PERSISTENT_KV_EXPERIMENTS.md` |
| Dense tree mask | analytic and measured in `TREE_ATTENTION_RESULTS.md` |

## Frozen benchmark definitions

* 100-task engine suite: `cheaprl/benchmarks/tasks.py` and `runner.py`, unchanged task inputs, assertions and candidates. Fair comparison is `scripts/run_interleaved.py` (mode order rotated).
* Original real-model RL experiment: `cheaprl/benchmarks/real_training.py` (8 dev multiple-choice tasks, 4 samples, T=0.9, 2 steps, AdamW lr 1e-3, LoRA r=4 on q/v). It is replayed exactly by `scripts/repair/rl_collapse_diag.py`.
* New learnable agent suite (frozen seed 1234): `cheaprl/benchmarks/agent_tasks.py`, `build_suite({"train":48,"dev":8,"test":16})`.

## Reproduction

```
git clone https://github.com/yashlabs-trying/cheapRL && cd cheapRL && git checkout 90fd51a
python -m pytest -q
```
