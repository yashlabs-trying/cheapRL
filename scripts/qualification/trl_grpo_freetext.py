"""TRL GRPOTrainer (upstream 5ae498c, isolated venv) on the same free-text tasks, matched to grpo_freetext.py:
Qwen2.5-0.5B-Instruct fp32 CPU, PEFT LoRA r8 alpha16 q/k/v/o, AdamW lr 1e-5, G=4, one prompt per step,
max_completion_length 128, temperature 1.0, beta 0, loss_type dapo, scale_rewards group, epsilon 0.2,
binary sandbox reward, same task order (seeded shuffle, TRL's own shuffling disabled).
Run with competitors/.venv-trl/Scripts/python.exe.  Stage timings come from wrapping TRL's own methods.
Documented-default variant (--defaults): only model, data, reward, steps, G, length and CPU are set; everything
else is TRL's default (bias-corrected KL flag irrelevant at beta 0; Bessel std; LR 1e-6; no LoRA = full fine-tune).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import sandbox  # noqa: E402
import train_tasks  # noqa: E402
from eval_tasks import SYSTEM, REV  # noqa: E402

TIMES = {"generate_and_score": 0.0, "generate": 0.0, "reward": 0.0, "compute_loss": 0.0, "training_step": 0.0}


def timed(obj, name, key):
    f = getattr(obj, name)

    def w(*a, **k):
        t0 = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            TIMES[key] += time.perf_counter() - t0
    setattr(obj, name, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--defaults", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    path = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=REV, local_files_only=True)
    train = train_tasks.build("train")
    order = list(range(len(train))); random.Random(a.seed).shuffle(order)
    rows = [train[i] for i in order[: a.steps]]
    by_prompt = {t["prompt"]: t for t in rows}
    ds = Dataset.from_list([{"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["prompt"]}]}
                            for t in rows])
    log = []

    def sandbox_reward(prompts, completions, **kw):
        t0 = time.perf_counter()
        out = []
        for p, c in zip(prompts, completions):
            task = by_prompt[p[-1]["content"]]
            text = c[0]["content"] if isinstance(c, list) else c
            r = sandbox.run({"answer.txt": text, "test.py": task["test"]}, ["python3", "-I", "test.py"], timeout=10)
            out.append(1.0 if r["rc"] == 0 else 0.0)
        TIMES["reward"] += time.perf_counter() - t0
        log.append(out)
        return out

    common = dict(output_dir=tempfile.mkdtemp(), use_cpu=True, num_generations=4, per_device_train_batch_size=4,
                  max_completion_length=128, max_steps=a.steps, logging_steps=1, report_to="none",
                  save_strategy="no", bf16=False, fp16=False, seed=a.seed, shuffle_dataset=False,
                  gradient_accumulation_steps=1, dataloader_num_workers=0)
    if a.defaults:
        cfg = GRPOConfig(**common)
        peft = None
    else:
        cfg = GRPOConfig(**common, learning_rate=1e-5, beta=0.0, loss_type="dapo", epsilon=0.2, temperature=1.0,
                         scale_rewards="group", num_iterations=1, max_grad_norm=1.0, weight_decay=0.0,
                         lr_scheduler_type="constant", warmup_steps=0)
        peft = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                          task_type="CAUSAL_LM")
    t_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(path)
    tr = GRPOTrainer(model=model, reward_funcs=sandbox_reward, args=cfg, train_dataset=ds, processing_class=tok,
                     peft_config=peft)
    load_s = time.perf_counter() - t_load
    timed(tr, "_generate_and_score_completions", "generate_and_score")
    timed(tr, "_generate", "generate")
    timed(tr, "compute_loss", "compute_loss")
    timed(tr, "training_step", "training_step")
    t0 = time.perf_counter()
    tr.train()
    wall = time.perf_counter() - t0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"system": "trl_defaults" if a.defaults else "trl_matched", "steps": a.steps, "load_s": round(load_s, 2),
           "train_wall_s": round(wall, 2), "stage_s": {k: round(v, 2) for k, v in TIMES.items()},
           "rewards": log, "log_history": tr.state.log_history,
           "config": {k: getattr(cfg, k) for k in ("learning_rate", "beta", "loss_type", "epsilon", "temperature",
                                                   "scale_rewards", "num_generations", "max_completion_length")},
           "peft": bool(peft)}
    (out / "trl_summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("system", "train_wall_s", "stage_s")}))


if __name__ == "__main__":
    main()
