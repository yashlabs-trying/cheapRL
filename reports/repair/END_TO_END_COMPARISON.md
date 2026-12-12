# End-to-end comparison: frozen 90fd51a vs repair branch

All measurements were taken on the same host (CPU only), and the repaired code was compared against the frozen code in the same run wherever possible.

| area | frozen 90fd51a | repaired | source |
|---|---|---|---|
| RL on held-out tasks | 10/30 → 4/30 (lr 1e-3, letter collapse A×30 → D×30, KL 1.43) | Test within −2..+5 of frozen (8/64) across 5 runs; no collapse; no significant learning | `rl_collapse_diag.json`, `rl_comparison.json` |
| RL success metric | Label match with a silent "A" fallback | Verified execution; position-invariant multiple-choice scoring | RL_FAILURE_ROOT_CAUSE.md |
| Group KV after fork + 1 token (P=512, N=8) | Fully materialized per branch (5.3 MB → 44.6 MB reported) | Prefix stored once: 70–96% less KV; greedy-identical | `kv_persistent.json` |
| Fork time | 6–300 ms | 0.3–6 ms | `kv_persistent.json` |
| Shared-prefix training attention | Mandatory dense T×T mask | Dense up to a 256 MB mask, then exact mask-free tree path | `tree_attention_rows.jsonl` |
| Packed training fwd+bwd vs independent (real model, 3 groups) | – | 15 s (dense) / 21.6 s (tree) vs 76 s | `real_grad_equiv.json` |
| 100-task cache benchmark, total speedup vs no reuse | 1.14× (cheap third 0.95×) | 2.64× (cheap third 2.37×) | `interleaved_repaired.json` |
| Tasks where the cache is faster than independent | 60/100 | 98/100 | same |
| Correctness on 100 tasks / invalid reuse | 100/100 / 0 | 100/100 / 0 | same |
| Subprocesses per 100 tasks | 879 counted, plus uncounted double runs | 488 | same |
| Scheduler | Prefix-affinity; simulator FCFS = affinity; real model worse than grouped | Removed (−160 lines) | `scheduler_qual.json` |
| `cheaprl/` code size | 4,629 lines | 5,601 lines (+21%) | COMPLEXITY_AUDIT.md |
| Test suite | 55 passed | see `pytest_final.txt` | – |

## Conditions not run

- **Combined throughput:** an end-to-end RL training run with every repaired component on vs every frozen component on, measured as wall-clock per useful update, was not run as a single experiment. The components were measured separately, as listed above.
- **GPU conditions:** BLOCKED; no GPU, and none rented.
