# Competitive scorecard

Legend: **+** cheapRL superior · **=** equivalent · **−** inferior · **N/A** not applicable · **UNTESTED**.

## Systems

| area | vs TRL | vs Transformers | vs vLLM (CPU) | vs veRL | evidence |
|---|---|---|---|---|---|
| GRPO math correctness | = (same objective to fp32; cheapRL keeps fp64) | N/A | N/A | = (advantage differs only by Bessel / eps) | MATHEMATICAL_CORRECTNESS |
| Shared-prefix KV bytes | + (TRL repeats prompts) | + (3–11× fewer bytes) | UNTESTED / see VLLM_COMPARISON | UNTESTED (GPU) | KV_CACHE_BENCHMARK |
| Shared-prefix decode speed | + (1.22× generation in e2e, different samples) | − (prefix reuse faster in 5/8 configs) | see VLLM_COMPARISON | UNTESTED | KV_CACHE_BENCHMARK |
| Process memory from KV savings | + | = (≤ 4.5% vs prefix reuse) | see VLLM_COMPARISON | UNTESTED | KV_CACHE_BENCHMARK |
| Packed shared-prefix training | + (2.2× update vs per-sequence) | + (no equivalent) | N/A | = in concept (remove-padding), UNTESTED | ATTENTION / E2E |
| Large-group memory | − (TRL has Liger chunked loss; cheapRL fails at 8×256×256) | = | N/A | UNTESTED | ATTENTION_BENCHMARK |
| Execution-result cache | + (TRL has none) | N/A | N/A | + (none) | EXECUTION_CACHE (3.05×) |
| Cache safety | – | – | – | – | 4 out-of-contract false hits, 3 open defects (F-01, F-18, F-19); independent design better |
| Scheduling | see SCHEDULING_BENCHMARK | – | − (no continuous batching) | − | SCHEDULING_BENCHMARK |
| End-to-end GRPO pipeline wall | **+ 2.0×** (1 seed, PARTIAL) | N/A | N/A | UNTESTED | END_TO_END |
| Generated-code sandbox | + (TRL has none built in) | N/A | N/A | UNTESTED | SECURITY_AUDIT (qualification sandbox, not in the package) |
| Algorithm breadth and diagnostics | − | N/A | N/A | − | COMPETITOR_ARCHITECTURE |

## Learning

| comparison | status |
|---|---|
| Base pass@1 (sealed / dev) | measured: 10% / 30% |
| cheapRL vs TRL, fixed data | UNTESTED |
| cheapRL vs TRL, fixed compute | UNTESTED |
| cheapRL vs TRL, time-to-target | UNTESTED |
| Any learning superiority claim | **none made** |
