# Failure atlas (Phase 5)

Every failure met in Phase 5 is listed: system defects, experiment defects, missed targets and operator errors. Nothing is omitted because it was embarrassing or later fixed.

## A. Defects in cheapRL found and fixed in Phase 5

| # | failure | how found | consequence if unfixed | fix | evidence |
|---|---|---|---|---|---|
| A1 | archive members could escape the workspace (absolute paths, `..`, links, devices); a restore could replace directories | Phase 4 F-01 / F-02 | arbitrary file write on cache restore | `artifacts/archive.py`: validated, all-or-nothing restore | 9 of 9 archive attacks rejected (SECURITY_REPAIR) |
| A2 | native-process "sandbox" was not isolation; file flood reached 200k files | Phase 4 F-03 | generated code ran with user privileges | `Sandbox` = bubblewrap with `--unshare-all`, read-only root, clearenv, prlimit, tmpfs `/work` (64 MiB, 4,096 inodes); refuses to run without isolation | 12 of 12 attacks contained |
| A3 | the cache could return false hits on ignored dirs and undeclared env vars | Phase 4 F-18 / F-19 | wrong verdicts served from cache | keys include dependency dirs and the declared env; audit gate in every entry point | adversarial suite: only out-of-contract cases remain (D3) |
| A4 | **a non-finite reward produced NaN advantages and corrupted the weights** | writing the spec-26 regression suite | silent policy destruction | `Trainer.step` refuses non-finite rewards before any update | `test_nonfinite_reward_is_refused_before_any_update` |
| A5 | **a non-finite gradient was applied** (clip_grad_norm does not stop NaN) | same | silent policy destruction | update refused; grads cleared; weights and version unchanged | `test_nonfinite_gradient_refuses_update` |
| A6 | **checkpoints were loaded with `weights_only=False`** (pickle: a checkpoint could execute code) and written non-atomically | same | code execution from a tampered checkpoint; a crash mid-save loses the run | `Trainer.save` (tmp + `os.replace`), `Trainer.load` (`weights_only=True`, layout check) | `test_checkpoint_is_atomic_safe_and_rejects_corruption` |
| A7 | lone-surrogate model output could crash job serialization | same | training stops on a malformed sample | answers sanitized (`encode("utf-8", "replace")`) | `test_malformed_model_outputs_are_scored_not_crashing` |
| A8 | rollout and loss allocated buffers on CPU regardless of the model device | code review for GPU readiness | crash on CUDA | device-aware allocation | dtype smoke on CPU; **CUDA itself untested** |
| A9 | prefill materialized full-vocabulary logits for every prompt token (~700 MB at 8 prompts) | RSS measurement in the rollout benchmark | 700 MB wasted per rollout batch | `logits_to_keep=1` | ROLLOUT_OPTIMIZATION |
| A10 | KL monitor ran a full reference forward on every step by default | e2e stage breakdown | 6–7% of train wall spent on a diagnostic | default `kl_every=10` | END_TO_END_COMPARISON |

## B. Experiment and harness defects (caught; affected results discarded or rerun)

| # | failure | effect | resolution |
|---|---|---|---|
| B1 | greedy reference used `generate()`, which applies Qwen's repetition_penalty 1.1 even when greedy | false "greedy mismatch" | reference changed to raw greedy (`repetition_penalty=1.0, top_k=None, top_p=None, temperature=None`) |
| B2 | memory harness initialized LoRA A **before** seeding | first-pass gradient comparison meaningless (cos 0.008) | seed moved before `inject_lora`; first-pass rows kept separately as `equivalence_invalid_first_pass` / `first_pass_rows` |
| B3 | compaction test: every row finished at the same step, so compaction never ran | test passed vacuously | prompt added that forces mid-batch finishes |
| B4 | fp16 smoke NaN, caused by the test suite's fp64 RMSNorm monkeypatch leaking into the smoke | false "fp16 unstable" | smoke uses a stock tiny Qwen; fp32 / bf16 / fp16 all finite |
| B5 | Phase 4 source export via `git archive \| tar` failed on Windows | Phase 4 e2e could not run | `git archive --format=zip` + `zipfile` |
| B6 | the vLLM stage ran without the user-space `libnuma` | first vLLM run failed (`libnuma.so.1` missing, `init_cpu_memory_env`) | `LD_LIBRARY_PATH` set in the runner |
| B7 | operator error: an unescaped `#` in a `sed` expression | one batch did not start (about 9 minutes lost) | fixed edit; batch rerun |
| B8 | `arch_metrics.py` imported a module removed by the simplification | "after" architecture metrics would crash | imports the canonical trainer |
| B9 | stale-adapter check compared greedy *tokens*, which are identical across adjacent versions | the check could not detect staleness | log-prob discrimination added: current version ≈1e-5, previous 1e-2–1e-1 (VLLM report) |
| B10 | report edit script used Python's Windows default encoding (cp1252) | one report emptied, one with mixed encodings | detected by a UTF-8 scan of all changed files; both repaired; scan rerun clean |
| B11 | prediction error: a pass@k model said dynamic sampling lowers yield per unit of generation | wrong conclusion drafted | measured e2e (3 repeats) showed 1.35× less wall per useful group; report corrected, model kept as a documented miss |

## C. Targets not met (stated, not hidden)

| target | measured | status |
|---|---|---|
| e2e ≥ 1.5× over Phase 4 | 1.28× (1 and 4 prompts/step, medians of 5 and 3) | NOT MET |
| rollout ≥ 2× over Phase 4 | 2.1–2.6× micro-benchmark; 1.43–1.56× inside training | PARTIAL |
| packed update faster than Phase 4 | not faster per trained token | NOT MET (no claim) |
| execution cache as fast as Phase 4 | 2.67× vs Phase 4's 3.05×; the independent design reaches 2.86× | slower, because Phase 4's speed included false hits |
| learning ≥ 30% less compute to equal quality | not measurable on this machine | BLOCKED / PARTIAL (LEARNING_QUALIFICATION) |
| (8,256,256) unchunked / chunked-only memory | guard skipped them (predicted 9.9 / 7.1 GB > free) | measured only with checkpointing |

## D. Known limitations that remain

1. Execution cache false hits outside its contract: files outside the declared tree, and a tool that lies about being read-only. Documented, not fixed.
2. Sandbox needs WSL2 + bubblewrap on Windows. Without it, untrusted execution is **refused**, never downgraded.
3. WSL transport flakiness (`0x8007274c`). Infra errors are retried 4 times, then raised, never scored as wrong.
4. Host memory pressure: free RAM fell to about 1.7 GB at times, caused by other applications and the user's own WSL work. One Phase 4 timing outlier (167.7 s) coincides with this.
5. Base-model behaviour: the impossible blind task (`b-ood-05`) was answered instead of abstained. The `deps` family is never solved on dev (0 of 48 samples at T = 1), so GRPO gets no signal there.
