# Round 2 implementation

Two changes were adopted (RESEARCH_DECISION_MATRIX.md). Both were implemented, or already present, before any Round 2 training.

**Frozen across all of Round 2:** the harness, the system prompt, the verifier, the reward, the task pool (train only), the LoRA shape (r8/α16 on q/k/v/o) and the GRPO hyperparameters. These are identical to V1.

## Change 1: verified supervised warm start (`scripts/phase6/sft.py`)

**Demonstrations (`sft.py roundtrip`)**
- For each of the 300 train tasks, the validated reference script is wrapped as one harness action: "```bash\n<reference>\n```". It contains no prose. This is the smallest reply the harness accepts.
- Each demonstration goes through the **same** path as a model answer: `extract_script` → sandboxed act → hidden verifier with a random token. Only passing demonstrations are kept.
- **Result: 300/300 passed** (`results/phase6/sft/demos.jsonl`, 122 s).
- Response length: median 60 tokens, max 159. Prompts: median 228 tokens + the system prompt.
- No dev, diag or blind task contributed anything. Every demonstration is a train-split reference, and the train split shares no template with the evaluation splits (DATASET_VALIDATION.md).

**Objective**
- Token-level cross-entropy on response tokens only (the prompt is masked). The loss **includes the `<|im_end|>` token**, so the model learns to stop immediately after the action (the target is F9).
- Loss is summed over the batch's response tokens and divided by their count. This is the standard SFT objective, with no RL component.

**Memory fix (implemented before the run)**
- The first version asked the model for logits at every position: about 1,000 positions × a 151,936-entry vocabulary in fp32 ≈ 0.6 GB per example.
- It now passes `logits_to_keep = len(response) + 1` and drops the last position. Logits are computed only at positions that predict response tokens.
- This is numerically identical: the same positions and the same loss, without materialising the rest.

**Settings**
- LoRA r8 initialised from seed 0, starting from the **original base** (not V1).
- AdamW lr 1e-4, linear warm-up over 16 examples, then cosine decay to 0.
- Batch 4, 2 epochs (600 example passes, 150 optimizer steps), grad-clip 1.0.
- Resumable `ckpt.pt` every 10 optimizer steps; free-RAM guard.

**Run** (`results/phase6/train/sft/log.jsonl`)
- 6,046 s wall.
- Loss per token: 0.86 (first 40 examples) → 0.37 (200) → about 0.06–0.10 (final epoch).
- Output: `adapter_final.pt` = **SFT-only control**.

## Change 2: GRPO with DAPO-style dynamic sampling (`train.py --dynamic`, cheapRL `Trainer`)

**Mechanism** (`cheaprl/training/trainer.py::_rollout`)
- After each rollout round, any prompt whose G = 4 rewards are all equal is redrawn with a new sampling seed, up to `max_resample` = 2 extra rounds. A group that is still uniform after that is kept and contributes no gradient.
- Every redrawn token is counted in `generated_tokens`, and the number of rounds in `draws`. No redrawn work is hidden from the compute accounting.

**Correctness check (on-policy)**
- Redraws use the **current** policy: no update happens between rounds of one step. Selecting which groups to keep is a filter on prompts, not on samples within a group, so advantages stay group-relative over the G samples actually drawn.
- One bias is documented: the logged mean training reward is pushed towards 0.5, because uniform groups are replaced. **For this reason, training reward is never compared across the dynamic and ordinary runs.**

**V2 configuration**
- `--init_adapter results/phase6/train/sft/adapter_final.pt --dynamic --steps 25 --max_hours 2.5`.
- lr 2e-5, 4 × G4, T 1.0, max_new 320, β 0, seed 0, snapshots at steps 10, 20 and 25.
- The task order is identical to V1's first 25 steps (same seed). Each step trains on the same prompts V1 saw at that step.

## Controls (same code, one flag or one starting point different)

| Run | Command difference from V2 | Status |
|---|---|---|
| SFT-only | no GRPO | done |
| V2-ordinary | no `--dynamic` | resumed after an interruption at step 14. Resume is exact: checkpoint holds LoRA + AdamW state + RNG + step, and the task order is a function of (seed, step). |
| V1-continued | resumes V1's own checkpoint from step 55 to step 80 (+25 steps, same optimizer state, same task stream) | running |
| TRL matched | `trl_matched.py --steps 3`, TRL GRPOTrainer, same model, LoRA, lr, batch, reward and first 12 tasks | queued |

**Interruption.** The Round 2 chain was stopped when the previous agent session ended, during V2-ordinary step 15. No partial step was saved. On restart, `train.py` reloaded the step-14 checkpoint, cut `log.jsonl`/`samples.jsonl` back to step 14, and continued.

**Time cap.** The `max_hours` cap counts from process start, so the resumed process got a fresh 2.5 h cap. The **25-step** cap is the binding budget for every Round 2 GRPO run.

## New analysis scripts

| Script | Purpose |
|---|---|
| `scripts/phase6/audit.py` | Rule-based F1–F14 classification from observable evidence |
| `scripts/phase6/ops.py` | Real operations per action |
| `scripts/phase6/trainstats.py` | Every budget accounting per run: updates, generated tokens, useful groups, wall/rollout hours, draws |
| `scripts/phase6/stats.py` | Wilson intervals, exact McNemar, category-stratified paired bootstrap (already present) |

## Not implemented, by decision

| Item | Reason |
|---|---|
| Curriculum | Measuring per-task difficulty would cost more than a training run |
| Reward shaping | Exploitation risk |
| Harness changes | Must stay identical across all models |
| Clip-higher | Inert when strictly on-policy |
| Dr. GRPO normalisation | Only rescales the update at G = 4 |
| Overlong filtering | Would remove the signal against repetition loops |
| Track B multi-turn | Not attempted; UNTESTED |
| Simulation assistance | Not attempted; UNTESTED |
