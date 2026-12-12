# Competitor architecture

All competitors are shallow clones in `competitors/`. Upstream code is run where practical. Every environment is isolated from cheapRL's production dependencies, which remain torch + transformers + numpy + psutil.

| framework | commit | how it was run here |
|---|---|---|
| TRL | `5ae498c` (1.21.0.dev0) | `competitors/.venv-trl` (`--system-site-packages`; adds peft 0.22, accelerate 1.16, datasets 5.1). Real `GRPOTrainer`. |
| Transformers | `228fb45` clone (source read); runtime is the installed 5.17.0 | `DynamicCache`, `StaticCache`, `batch_repeat_interleave` prefix reuse, `generate`. |
| vLLM | `6bd44f0`; wheel `vllm-0.35.0+cpu` | WSL2 Ubuntu, Python 3.12 venv `~/vllm-qual/.venv`, CPU backend (AVX-512). |
| veRL | `bb7ae42` | Source audit; GRPO advantage function executed from source (VERL_ARCHITECTURE_AUDIT.md). |

## Pipeline comparison

| stage | cheapRL (20377fb) | TRL GRPOTrainer | veRL | vLLM (inference only) |
|---|---|---|---|---|
| Rollout engine | HF model + `SegmentedCache` (shared prompt KV stored once; per-branch suffix buffers) | `transformers.generate` / `generate_batch` (paged, continuous batching) or vLLM (server or colocate) | vLLM / SGLang | PagedAttention, block-hash prefix caching, continuous batching |
| Group prompts | prefilled **once** | repeated G times by `RepeatSampler`; with vLLM, prefix caching dedupes them | repeated; engine prefix cache dedupes | automatic prefix caching (16-token blocks) |
| Reward | sandbox / verifier subprocess (memoized per answer) | user reward functions (sync or async) | reward workers / functions | – |
| Advantage | group mean / population std (eps 1e-4); zero-variance group dropped | mean / Bessel std (eps 1e-4); group/batch/none scaling; zero-variance groups kept at A=0 | registry (GRPO: Bessel std, eps 1e-6) | – |
| Loss | dapo token-mean; PPO clip (asymmetric optional); optional k3 KL | dapo default; also grpo, bnpo, dr_grpo, cispo, sapo, …; KL bias correction default on | token-mean default; dual-clip PPO | – |
| Training pass | one packed forward per group (dense mask or segmented attention) | padded batch forward, `logits_to_keep`; optional Liger chunked loss | remove-padding varlen packing, dynamic batch size | – |
| Log-prob precision | model dtype (fp32) | always fp32 | fp32 | – |
| Diagnostics | reward, mixed groups, ratio, clip; no entropy | reward, std, entropy, clip ratios (low/high/region), KL, lengths, timings | extensive | – |

## Architectural takeaways (evidence in the per-area reports)

1. **The same core algorithm.** cheapRL ≡ TRL (`loss_type=dapo`, `scale_rewards=group`, `beta=0`) to fp32 precision on 13 edge cases. The remaining differences are the Bessel factor and zero-variance-group accounting (MATHEMATICAL_CORRECTNESS.md).
2. **cheapRL's only structural novelty is sharing the prompt within a group**, both in rollout KV and in the training forward. TRL (transformers path) and plain HF repeat the prompt G times. vLLM achieves the same KV dedupe automatically with prefix caching, at block granularity.
3. **Competitors win on engine efficiency.** cheapRL's decode loop is per-token Python with HF modules. vLLM's CPU kernels and continuous batching are the reference for throughput (VLLM_COMPARISON.md, SCHEDULING_BENCHMARK.md).
4. **Competitors offer far more algorithm surface** (TRL loss types, veRL estimators). cheapRL deliberately has one objective; this audit does not recommend expanding it, except dual-clip and a log-ratio clamp.
