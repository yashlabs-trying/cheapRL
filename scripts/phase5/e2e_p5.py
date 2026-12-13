"""Phase 5 end-to-end GRPO run on the canonical trainer (cheaprl.training.trainer), same workload as the Phase 4
e2e (scripts/qualification/grpo_freetext.py: train_tasks 'train' split, shuffled with Random(seed), Qwen2.5-0.5B
fp32 + LoRA r8/alpha16 on q,k,v,o, AdamW lr 1e-5, T=1.0, G=4, max_new 128, grad clip 1.0, sandboxed binary reward).
Differences are all Phase 5 changes: batched rollout, batched sandbox verification with reuse, chunked loss.
Resumable: state.pt is written after every step; a changed config refuses to resume.
Usage: python scripts/phase5/e2e_p5.py --out DIR [--steps 4 --prompts_per_step 1 ...]"""
from __future__ import annotations
import argparse, json, os, random, sys, time
from dataclasses import asdict
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "qualification"))
from cheaprl.environments.sandbox import Sandbox, SandboxLimits  # noqa: E402
from cheaprl.inference.model import LocalModel  # noqa: E402
from cheaprl.training.lora import inject_lora  # noqa: E402
from cheaprl.training.trainer import Task, TrainConfig, Trainer, Verifier  # noqa: E402
import train_tasks  # noqa: E402
from eval_tasks import REV, SYSTEM  # noqa: E402


def to_task(t: dict) -> Task:
    return Task(id=t["id"], prompt=t["prompt"], files={"test.py": t["test"]}, family=t.get("family", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--split", default="train")
    for f, v in asdict(TrainConfig()).items():
        ap.add_argument(f"--{f}", type=(lambda s: s.lower() in ("1", "true")) if isinstance(v, bool) else
                        (float if isinstance(v, float) or v is None else int), default=v)
    a = ap.parse_args()
    cfg = TrainConfig(**{f: getattr(a, f) for f in asdict(TrainConfig())})
    cfg.prompts_per_step = int(cfg.prompts_per_step)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    t_load = time.perf_counter()
    model = LocalModel(revision=REV)
    layers = inject_lora(model.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=8, alpha=16)
    sb = Sandbox(SandboxLimits(timeout_s=10))
    sb.verify()
    tr = Trainer(model, layers, cfg, Verifier(sb), system=SYSTEM)
    load_s = time.perf_counter() - t_load
    ck = out / "state.pt"
    if ck.exists():
        tr.load(ck)
    train = [to_task(t) for t in train_tasks.build(a.split)]
    order = list(range(len(train))); random.Random(cfg.seed).shuffle(order)
    log = open(out / "steps.jsonl", "a")
    t_run = time.perf_counter()
    while tr.step_idx < a.steps:
        s = tr.step_idx
        batch = [train[order[(s * cfg.prompts_per_step + j) % len(train)]] for j in range(cfg.prompts_per_step)]
        rec = tr.step(batch)
        rec["verifier"] = {"executed": tr.verifier.executed, "reused": tr.verifier.reused,
                           "seconds": round(tr.verifier.seconds, 2)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        tr.save(ck)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()
                          if k in ("step", "reward_mean", "useful_groups", "rollout_s", "verify_s", "loss_s", "step_s")}),
              flush=True)
    (out / "run_summary.json").write_text(json.dumps({"cfg": asdict(cfg), "steps": a.steps, "load_s": round(load_s, 2),
                                                      "train_wall_s": round(time.perf_counter() - t_run, 2)}))


if __name__ == "__main__":
    main()
