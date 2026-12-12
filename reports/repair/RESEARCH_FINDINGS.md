# Research Findings and Adoption Matrix

Nothing below was installed as a dependency. The verdicts are on *mechanisms*. "Verbatim" means read from source in this milestone (TRL `grpo_trainer.py`/`grpo_config.py` and verl `core_algos.py`, main branches, via a fetch subagent). Everything else is from the papers and is stated at the level we are confident of.

## Reinforcement learning

| Source | Mechanism | Relevance to the observed failure | Adopted in cheapRL | Evidence |
|---|---|---|---|---|
| DeepSeekMath GRPO | group-relative advantage, PPO clip, KL to reference | base objective | kept (unchanged math) | fp64 equivalence and regression tests |
| DAPO | **dynamic sampling** (drop all-0/all-1 groups, resample) | 7/8 of the original groups were zero-variance | tested at an **equal token budget** | `RL_RECIPE_EXPERIMENTS.md` |
| DAPO | clip-higher ε_hi > ε_lo | counters entropy collapse | available (`clip_high`), not retained by default | entropy did not collapse at small lr |
| DAPO | token-level loss over the whole batch | stable step size independent of group count | **adopted** (`ntok_norm` = batch tokens) | matches TRL default `loss_type="dapo"` (verbatim) |
| Dr. GRPO | remove std scaling and 1/|o| length normalization (bias) | with binary rewards, std scaling reweights hard/easy groups | `scale_by_std` switch, ablated | `RL_RECIPE_EXPERIMENTS.md` |
| TRL | logprobs from `logits/T` for old, ref and policy (TRL passes `temperature` into its logprob routine; the division itself was not seen verbatim) | the frozen code logged T=1 logprobs while sampling at T=0.9 | **adopted** | audit A7 |
| TRL | `scale_rewards` group/batch/none, default group, eps 1e-4 (verbatim) | — | equivalent default | — |
| TRL | `beta=0` default; k3 KL `exp(ref-lp)-(ref-lp)-1` | KL is optional | optional β with a **LoRA-disabled reference** (no second model copy) | tested |
| TRL | `num_iterations=1` (verbatim) | the frozen run used 2 epochs on one batch at lr 1e-3, and ratios reached 4.5 | adopted μ=1 | root cause |
| TRL | `vllm_importance_sampling_correction` (sequence mask, clip 3.0) | needed only when a different engine samples | not needed (same fp32 model samples and trains; logged logprobs verified) | `REAL_MODEL_GRADIENT_EQUIVALENCE.md` |
| verl | `norm_adv_by_std_in_grpo` (True default, eps 1e-6), `loss_agg_mode` (token-mean typical) | independent confirmation of the above | consistent | — |
| verl | recompute old logprobs with the trainer instead of trusting the rollout engine | — | we log at sampling time and *verify* against recomputation | — |

## KV sharing

| Source | Mechanism | Local applicability | Decision |
|---|---|---|---|
| vLLM paged KV / prefix caching | block tables, refcounts, hash-based block reuse, copy-on-write of the partial last block | CUDA-only engine | not used locally; design reference |
| **transformers 5.17 `PagedAttentionCache`** (installed) | block sharing, prefix hash, `fork_request` copies only incomplete blocks | present on CPU, but `paged\|sdpa` re-gathers K/V with `index_select` and `repeat_kv` **every step** (a transient O(N·(P+S)) copy) inside a threaded continuous-batching manager | Candidate A: persistent storage is shared, but per-step traffic is not reduced; rejected as heavier than needed |
| SGLang RadixAttention | radix-tree prefix cache + scheduling | GPU server | not used |
| **Hydragen** | split attention into shared-prefix and suffix parts; batch all queries against the prefix as one GEMM; merge exactly with log-sum-exp | pure tensor algebra, works on CPU | **adopted** (`segkv.py`) |
| FlashInfer cascade attention | the same decomposition, multi-level, GPU kernels | CUDA | design reference for nested levels |

## Tree training attention

| Source | Mechanism | Local applicability | Decision |
|---|---|---|---|
| AReaL / Tree Training / AReaL-DTA | packed trajectory trees; dense tree masks scale O(T²); dynamic tree attention computes only ancestor pairs | GPU kernels | the decomposition is reproduced in pure PyTorch for one shared level |
| FlexAttention BlockMask | block-sparse masks with forward and backward | **needs compiled kernels**: no C++ compiler on this host, so inductor cannot build CPU kernels; eager mode materializes the full score matrix | **BLOCKED locally**; GPU experiment specified in `TREE_ATTENTION_RESULTS.md` |
| Hydragen decomposition reused for training | branch queries × prefix keys as one GEMM, plus per-branch causal blocks, LSE merge, differentiable | runs with autograd on CPU | **adopted** (`tree_attention.py`) |

## Cache and scheduling

| Concept | Source | Decision |
|---|---|---|
| Cost-aware admission (cache only when saved work > bookkeeping) | sccache/Bazel practice; the standard expected-cost model | measured in `CACHE_PROFITABILITY.md` |
| Content-addressed Merkle fingerprints | Bazel, git | the existing full-tree hash is already content-based; incremental reuse is evaluated there |
| Prefix-aware scheduling | SGLang, vLLM continuous batching | grouped rollouts already give one prefill per group; the custom affinity simulator is removed (`SCHEDULER_QUALIFICATION.md`) |
