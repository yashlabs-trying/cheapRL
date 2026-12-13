# Competitive scorecard (Phase 5)

**Setup:** every number was measured on the same machine (i5-1155G7, 4 threads, 15.7 GB, CPU only) with Qwen2.5-0.5B-Instruct fp32.

**Labels:**
- **N/A** = outside that framework's responsibility.
- **UNTESTED** = not performed.
- **computed** = analytic from tensor shapes, not measured.

No combined score is produced.

| metric | Phase 4 cheapRL | Phase 5 cheapRL | TRL 1.21 (GRPOTrainer) | Transformers 5.17 | vLLM 0.35 CPU |
|---|---|---|---|---|---|
| **rollout throughput, in training** (e2e, 1 prompt × G4, generated tok/s) | 5.36 | **8.34** | 5.34 | N/A (TRL's engine here) | UNTESTED in training |
| rollout throughput, in training (4 prompts × G4) | 8.61 | **12.58** | UNTESTED | — | — |
| rollout throughput, micro (4 prompts × G4 × 128 fixed) | 9.62 | **20.29** | — | the decode engine under both cheapRLs | Phase 4: 1.2–2.0× faster than Phase 4 cheapRL with prefix caching |
| decode latency per step (4 rows; 16 rows) | 0.42 s; groups sequential: 4 × 0.42 s | 0.39 s; **0.79 s for all 16** | UNTESTED | — | UNTESTED (offline API) |
| KV physical storage, 4 prompts × G4, P≈100, S=128 (computed, fp32, 24.6 KB/token) | 15 MB live (prefix stored once, groups sequential) | 90 MB (prefix ×G, all groups live) | as Transformers | 90 MB (`repeat_interleave`) | ≈61 MB (paged, prefix shared) |
| peak process memory, update (8,256,64) | 5,214 MB | **4,235 MB** default (64 MiB chunks); **3,626 MB** with activation ckpt | UNTESTED at this shape | N/A | N/A |
| (8,256,256) update | **BLOCKED** | **3,791 MB, completes** | UNTESTED | N/A | N/A |
| packed update time (8,256,64), per step | ≈15.5 s (same dense algorithm) | 15.3 s; 23.5 s with ckpt | UNTESTED at this shape; e2e update 100.6 s vs 14.8 s | N/A | N/A |
| reward execution time (e2e, 4 steps, 16 samples) | 6.78 s | **2.15 s** | 5.59 s | N/A | N/A |
| reward execution time (4 steps, 64 samples) | 20.75 s | **3.81 s** | UNTESTED | N/A | N/A |
| **end-to-end train wall** (4 steps, 1 prompt × G4; median of 5) | 113.5 s | **89.0 s** (1.28×) | 217.3 s (**Phase 5 2.44× faster**) | N/A | N/A |
| end-to-end train wall (4 steps, 4 prompts × G4; median of 3) | 428.4 s | **334.2 s** (1.28×) | UNTESTED | N/A | N/A |
| CPU-hours to target quality | UNTESTED | UNTESTED (needs ≥ 3 seeds × long runs; LEARNING_QUALIFICATION) | UNTESTED | N/A | N/A |
| verified learning improvement | none (Phase 4: no significant gain) | **UNTESTED**: single-seed pilot only, no claim | UNTESTED | N/A | N/A |
| out-of-distribution performance (blind 30-task set) | base model 7/29 = 0.241 pass@1 (+ 1 abstention task failed) | trained model UNTESTED | UNTESTED | N/A | N/A |
| exact training math vs independent fp64 reference | ≈1e-15 | ≈1e-15 (incl. chunked loss; 3-step Adam ≈2e-14) | ≈1e-6 (fp32 by design) | N/A | N/A |
| untrusted-code isolation | native process (**not isolation**) | bubblewrap, refuses without it | user-supplied reward function (none) | N/A | N/A |
| dependency footprint | numpy mandatory; torch + transformers for training | **none mandatory**; torch + transformers for training | 12 direct: accelerate, datasets, pandas, pyarrow, … + torch + transformers | torch, tokenizers, safetensors, … | 72 direct; venv 3.3 GB |
| package size | 5,601 lines, 31 files | **2,577 lines, 20 files** | 66,886 lines (`trl/`; GRPO trainer files 4,952) | — | — |

## Where the others remain superior

- **vLLM.** Paged KV with automatic prefix sharing, continuous batching, and GPU kernels. Its KV footprint is lower than cheapRL's repeated cache. With prefix caching it was 1.2–2.0× faster at serving in Phase 4. Per-version LoRA serving is correct (VLLM_REVERSE_ENGINEERING). It is the right tool for large models and GPUs.
- **TRL.** Breadth: many algorithms (DPO, PPO, RLOO, online DPO, SFT), multi-GPU via Accelerate/DeepSpeed, a vLLM integration and a large user base. cheapRL implements GRPO only.
- **veRL.** Distributed placement, FSDP/Megatron and rollout/train colocation. None of this is in scope for cheapRL.
- **Transformers.** It is the model and cache substrate cheapRL relies on, and it is not replaced.
