# Final verdict (Phase 5)

**Branch:** `phase5/optimization-and-learning`, from `165c9b9`. Committed locally; not pushed, not released.

**Platform:** CPU only, i5-1155G7, 15.7 GB, Qwen2.5-0.5B-Instruct fp32 + LoRA r8.

**Rules followed**
- Numbers are medians of ≥ 3 repeats (≥ 5 for the Phase 4 retest).
- Ratios are never added or multiplied.
- Everything not run is marked UNTESTED.

## The 15 questions

**1. Which mechanisms were adopted from vLLM?**
- None as code. vLLM stays an optional external backend.
- Adopted as *protocol*: a fresh LoRA id per policy version, plus a log-prob stale-weight check. Verified correct on CPU: the current version matches to ≈1e-5, the previous version differs by 1e-2 to 1e-1.
- Adopted as *idea*: share the prompt prefix across a group, which cheapRL does with Transformers' cache API, and free finished rows (compaction), which is the GRPO-relevant part of continuous batching.

**2. Which mechanisms were adopted from Transformers?**
- `DynamicCache.batch_repeat_interleave` (prefix fork).
- `batch_select_indices` (compaction).
- `logits_to_keep=1` (prefill).
- 4-D additive masks (exact sibling-isolated packed loss).
- Explicit `position_ids` with left padding.
- Optional gradient checkpointing.
- Also documented: `generate()` applies Qwen's repetition penalty even when greedy, so references use raw decoding.

**3. Which mechanisms were adopted from TRL and veRL?**
- Chunked LM-head log-probs, recomputed in backward.
- An optional `sample_std` switch for TRL/veRL parity.
- Optional dynamic sampling (DAPO / veRL style, ≤ 3 draws).
- An optional asymmetric `clip_high`.
- The stability metrics TRL logs: KL, clip fraction, entropy, ratios.
- Zero-variance handling is cheapRL's own and differs deliberately:
  - groups are dropped only when β = 0, where dropping is exact;
  - they are kept when β > 0, where dropping would change the gradient by 1.4e-2.

**4. Which mechanisms were investigated and rejected?**
- CPU tree attention: slower everywhere.
- segkv / custom KV: break-even P·G ≳ 16k tokens, versus ≤ 1k here.
- `StaticCache`.
- Length-aware batching: needs privileged lengths.
- The scheduling pipeline and trajectory-tree dedupe: neutral.
- MemoryEnv / ContainerEnv.
- vLLM as default rollout on CPU: no throughput gain at 0.5B, LoRA path 1.6–2× slower than base, 69 s start, +2.3 GB.
- veRL's distributed stack: out of scope.
- Interim finding: my pass@k model predicted dynamic sampling would lower yield per unit of generation; the end-to-end measurement contradicted it (see 11).

**5. How many unnecessary lines were removed?**
- **3,024 net** (package 5,601 → 2,577 lines, 31 → 20 files; import latency 7.9 → 3.0 s), after adding 393 lines of security code.
- Four GRPO loss implementations → one objective; four decode loops → one.
- Zero mandatory dependencies.

**6. Are all critical security defects fixed?**
- **Yes, for the confirmed critical/high set:** archive escape (F-01/F-02), the non-isolating executor (F-03), the collapse recipe (F-04), and cache false hits (F-18–F-21).
- Phase 5 regression work also found and fixed: weights corrupted by NaN rewards or gradients, pickle-executing checkpoint loads, and non-atomic saves.
- Evidence: 9 / 9 archive attacks rejected, 12 / 12 sandbox attacks contained.
- Remaining by design: cache false hits outside its declared contract (files outside the tree, a tool lying about being read-only).

**7. How much faster is rollout generation?**
- 2.1–2.6× in multi-group micro-benchmarks.
- Compaction adds 1.7–1.9× on EOS workloads (separate measurement).
- **1.46–1.56× inside real training.**

**8. How much lower is peak training memory?**
- With chunked loss + activation checkpointing: −30% at (8,256,64) and −42% at (8,1024,16).
- Chunked loss alone: −19% at (8,256,64) with the 64 MiB default (256 MiB chunks gave only −3%); −1% at (8,1024,16).
- (8,256,256), BLOCKED in Phase 4, now completes at 3.8 GB.

**9. Does cheapRL retain exact training mathematics?**
- **Yes.** All 13 math-qualification cases pass:
  - packed (with chunked loss) vs the independent fp64 reference ≈ 1e-15;
  - 3-step Adam ≈ 2e-14;
  - sibling isolation Δ = 0;
  - Qwen fp32 chunked vs unchunked gradients ≤ 1.4e-5 relative (fp32 rounding).

**10. Is the complete pipeline faster than TRL?**
- **Yes, on this CPU workload: 2.44×** (89.0 vs 217.3 s, median of 5, identical rewards across repeats).
- Against Phase 4: 1.28×, which is below the proposed 1.5× target.

**11. Does the model actually improve?**
- **UNTESTED.** A multi-seed learning run was infeasible: about 46 h serial, and SFT data does not exist.
- A single-seed 20-step pilot went from 0.30 to 0.35 dev pass@1 (+1 task, p = 1.0). That is not evidence.
- Dynamic sampling raised useful groups per step from 6/16 to 10/16 and lowered train wall per useful group by about 1.3–1.4×. That measures signal-efficiency, not learning.

**12. Does cheapRL achieve equivalent intelligence at lower computational cost?**
- **UNTESTED.** Only implementation efficiency is measured: the same GRPO work runs 2.44× faster than TRL and 1.28× faster than Phase 4.

**13. Where do existing frameworks remain superior?**
- vLLM: KV memory (paged, shared prefix), continuous batching, GPU serving.
- TRL: algorithm breadth, multi-GPU, ecosystem.
- veRL: distributed RL at scale.
- Transformers: it is cheapRL's substrate.

**14. What remains untested?**
- Learning improvement and compute-to-quality, ≥ 3 seeds; conditions B–G as learning runs.
- All GPU behaviour: CUDA, bf16 kernels, FlashAttention with 4-D masks.
- vLLM full-weight sync and GPU LoRA.
- Trained-model OOD (blind) and sealed performance.
- TRL peak memory at (8,256,64).
- (8,256,256) without checkpointing (the guard skipped it).

**15. Is cheapRL genuinely differentiated?**
- **Conditionally.** It is a small (2.6k lines), dependency-free, exact GRPO trainer with real untrusted-code isolation and per-step stability logs. It does 2.44× more GRPO work per CPU-second than TRL here.
- That is a real *implementation* advantage on small-model CPU RL.
- It is **not** yet a demonstrated *learning* advantage, and nothing here shows it on GPUs or at scale.

## Capability verdicts

| capability | verdict | basis |
|---|---|---|
| security: archive restore | **GO** | 9 / 9 attacks rejected; tests |
| security: untrusted code execution (bubblewrap; refuses otherwise) | **GO** (Linux / WSL2) | 12 / 12 contained; refuses without isolation |
| security: checkpoints and non-finite guards | **GO** | regression tests |
| exact GRPO math (packed, chunked) | **GO** | ≈1e-15 fp64; fp32 ≤ 9e-6 |
| batched rollout + compaction | **GO** | 2.1–2.6× micro, 1.5× in training, token-identical greedy |
| rollout ≥ 2× over Phase 4 end to end | **NO GO** | 1.46–1.56× |
| chunked loss | **GO** | exact, no time cost; −19% peak at (8,256,64) with 64 MiB chunks |
| activation checkpointing (opt-in) | **GO** | −30–42% peak, +28–52% update time |
| (8,256,256) training | **GO** | completes at 3.8 GB |
| batched reward execution + verdict reuse | **GO** | 3.2–5.4× reward stage |
| execution cache (security-correct) | **CONDITIONAL GO** | 2.67× and 100 % correct, but 7% slower than the independent design |
| simplification | **GO** | −3,024 lines, one GRPO path |
| e2e faster than TRL | **GO** (CPU, 0.5B) | 2.44× |
| e2e ≥ 1.5× over Phase 4 | **NO GO** | 1.28× |
| dynamic sampling | **CONDITIONAL GO** | more useful groups per wall-second (measured); learning impact UNTESTED |
| vLLM LoRA backend (optional) | **CONDITIONAL GO** | sync correct on CPU; not integrated; no CPU speed benefit |
| learning effectiveness | **UNTESTED** | multi-seed run infeasible; pilot not significant |
| learning efficiency (≥ 30% less compute) | **UNTESTED** | — |
| SFT / SFT → GRPO | **UNTESTED** | no demonstration data |
| GPU readiness | **UNTESTED** (code device-aware; dtype smoke passes on CPU) | no CUDA device |

## Licensing and provenance

- cheapRL: MIT.
- Competitors inspected as read-only checkouts in `../competitors`, all **Apache-2.0**:
  - TRL `5ae498c`
  - veRL `bb7ae42`
  - vLLM `6bd44f0`
  - Transformers `228fb45`
- **No source code was copied** from any of them. Adopted ideas were re-implemented, or used through Transformers' public API at runtime.
- `scripts/phase5/_phase4_segkv.py` is a verbatim copy of cheapRL's own Phase 4 code (MIT), kept only as a benchmark baseline.
- Runtime dependencies used in experiments: torch 2.14 (BSD-3), transformers 5.17 (Apache-2.0), TRL 1.21.0.dev0 and vLLM 0.35.0 in isolated environments (Apache-2.0), bubblewrap (LGPL-2.0+, system binary, not distributed).
- Model: Qwen2.5-0.5B-Instruct (Apache-2.0), revision `7ae557604adf67be50417f59c2c2f167def9a775`.

## Reproduce

```
python scripts/phase5/qualify_p5.py            # all stages, resumable (results/phase5/.done)
python scripts/phase5/qualify_p5.py <stage>…   # e.g. e2e_phase5 e2e_trl memory pilot
python scripts/phase5/e2e_summary.py           # medians / IQR / CV
```
