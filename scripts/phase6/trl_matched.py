"""TRL GRPOTrainer on the SAME Phase 6 engineering tasks, matched to scripts/phase6/train.py (subset comparison).

Run with the isolated TRL venv:  ..\\competitors\\.venv-trl\\Scripts\\python.exe scripts/phase6/trl_matched.py --steps 3
Matched: Qwen2.5-Coder-0.5B-Instruct fp32 CPU, PEFT LoRA r8 alpha16 q/k/v/o, AdamW lr 2e-5 constant, 4 prompts x G=4
per step, max_completion_length 320, temperature 1.0, beta 0, loss_type dapo (token-level), group-scaled rewards,
epsilon 0.2, grad clip 1.0, same task order as train.py seed 0 (first steps*4 tasks), same harness reward
(extract_script -> sandboxed act -> hidden verifier). Differences that remain: TRL uses Bessel std; TRL's own
generation path (transformers generate) instead of cheapRL's rollout engine.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench import load  # noqa: E402
from env import SYSTEM, Env, extract_script  # noqa: E402

TIMES = {"generate_and_score": 0.0, "generate": 0.0, "reward": 0.0, "compute_loss": 0.0, "training_step": 0.0}
REV = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"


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
    ap.add_argument("--steps", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE.parents[1] / "results" / "phase6" / "trl_matched"))
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    pool = load("train")
    ids = list(range(len(pool)))
    random.Random(f"{a.seed}:0").shuffle(ids)  # identical to train.py's epoch-0 order
    rows = [pool[i] for i in ids[: a.steps * 4]]
    by_prompt = {t.prompt: t for t in rows}
    ds = Dataset.from_list([{"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t.prompt}]}
                            for t in rows])
    env, log = Env(), []

    def env_reward(prompts, completions, **kw):
        t0 = time.perf_counter()
        tasks = [by_prompt[p[-1]["content"]] for p in prompts]
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        scripts = [extract_script(x) for x in texts]
        run = [i for i, s in enumerate(scripts) if s is not None]
        res = env.run_scripts([tasks[i] for i in run], [scripts[i] for i in run]) if run else []
        rr = dict(zip(run, res))
        out = [rr[i]["reward"] if i in rr else 0.0 for i in range(len(texts))]
        TIMES["reward"] += time.perf_counter() - t0
        log.append({"task_ids": [t.id for t in tasks], "rewards": out})
        return out

    cfg = GRPOConfig(output_dir=tempfile.mkdtemp(), use_cpu=True, num_generations=4, per_device_train_batch_size=16,
                     max_completion_length=320, max_steps=a.steps, logging_steps=1, report_to="none",
                     save_strategy="no", bf16=False, fp16=False, seed=a.seed, shuffle_dataset=False,
                     gradient_accumulation_steps=1, dataloader_num_workers=0, learning_rate=2e-5, beta=0.0,
                     loss_type="dapo", epsilon=0.2, temperature=1.0, scale_rewards="group", num_iterations=1,
                     max_grad_norm=1.0, weight_decay=0.0, lr_scheduler_type="constant", warmup_steps=0)
    peft = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      task_type="CAUSAL_LM")
    path = snapshot_download("Qwen/Qwen2.5-Coder-0.5B-Instruct", revision=REV, local_files_only=True)
    t_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(path)
    tr = GRPOTrainer(model=model, reward_funcs=env_reward, args=cfg, train_dataset=ds, processing_class=tok,
                     peft_config=peft)
    load_s = time.perf_counter() - t_load
    for n, k in (("_generate_and_score_completions", "generate_and_score"), ("_generate", "generate"),
                 ("compute_loss", "compute_loss"), ("training_step", "training_step")):
        if hasattr(tr, n):
            timed(tr, n, k)
    t0 = time.perf_counter()
    tr.train()
    wall = time.perf_counter() - t0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"system": "trl_matched_phase6", "steps": a.steps, "load_s": round(load_s, 2), "train_wall_s": round(wall, 2),
           "stage_s": {k: round(v, 2) for k, v in TIMES.items()}, "reward_calls": log,
           "log_history": tr.state.log_history}
    (out / "trl_summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("system", "train_wall_s", "stage_s")}))


if __name__ == "__main__":
    main()
