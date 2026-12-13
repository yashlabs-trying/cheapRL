"""Phase 6 Track A (one-shot executable actions) GRPO training with cheapRL's Trainer.

  python scripts/phase6/train.py --tag v1 --steps 80 [--init_adapter PATH] [--pool train|ids-file] [--dynamic]

Resumable: results/phase6/train/<tag>/ckpt.pt (atomic) is written every --save_every steps and an adapter snapshot
adapter_stepNNN.pt every --snap_every steps; restarting with the same arguments continues from the checkpoint and the
same task order. Every step logs Trainer diagnostics (log.jsonl) and every sampled completion with its reward and
verifier detail (samples.jsonl) for the failure audit. The model only ever sees train-split tasks.

This is ONE-SHOT executable RL (one action script per episode, outcome reward). It is not multi-turn agent RL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import psutil
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
from bench import load  # noqa: E402
from env import SYSTEM, Env, extract_script  # noqa: E402
from evaluate import MODELS  # noqa: E402


class EnvVerifier:
    """Trainer-compatible verifier: answer text -> action script -> sandboxed act + hidden check -> 0/1.
    Memoised on (task digest, script) for deterministic outcomes; sandbox infra errors propagate (never scored)."""

    def __init__(self, env: Env):
        self.env, self.memo, self.last = env, {}, []
        self.executed = self.reused = 0
        self.seconds = 0.0

    def __call__(self, tasks, answers):
        t0 = time.perf_counter()
        scripts = [extract_script(a) for a in answers]
        keys = [hashlib.sha256((t.digest() + "\0" + (s or "")).encode()).hexdigest() for t, s in zip(tasks, scripts)]
        todo = {}
        for i, (k, s) in enumerate(zip(keys, scripts)):
            if s is not None and k not in self.memo and k not in todo:
                todo[k] = i
        self.reused += sum(1 for s in scripts if s is not None) - len(todo)
        if todo:
            idx = list(todo.values())
            res = self.env.run_scripts([tasks[i] for i in idx], [scripts[i] for i in idx])
            self.executed += len(idx)
            for k, r in zip(todo, res):
                self.memo[k] = (r["reward"], r["detail"], r["output"][-600:])
        out, self.last = [], []
        for t, a, s, k in zip(tasks, answers, scripts, keys):
            rew, det, o = (0.0, "invalid: no executable action", "") if s is None else self.memo[k]
            out.append(rew)
            self.last.append({"id": t.id, "reward": rew, "valid": s is not None, "detail": det, "text": a, "exec": o})
        self.seconds += time.perf_counter() - t0
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--model", default="coder05"); ap.add_argument("--init_adapter", default=None)
    ap.add_argument("--pool", default="train", help="'train' or a file with one train task id per line")
    ap.add_argument("--prompts_per_step", type=int, default=4); ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--max_new", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=1.0); ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--dynamic", action="store_true"); ap.add_argument("--max_resample", type=int, default=2)
    ap.add_argument("--clip_high", type=float, default=None); ap.add_argument("--kl_beta", type=float, default=0.0)
    ap.add_argument("--save_every", type=int, default=1); ap.add_argument("--snap_every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--min_free_mb", type=int, default=1200)
    ap.add_argument("--max_hours", type=float, default=10.0)
    a = ap.parse_args()
    from cheaprl.inference.model import LocalModel
    from cheaprl.training.lora import inject_lora
    from cheaprl.training.trainer import TrainConfig, Trainer
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    out = ROOT / "results" / "phase6" / "train" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "args.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != vars(a):
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), v) for k, v in vars(a).items() if old.get(k) != v and k not in ("steps", "max_hours")}
        if diff:
            raise SystemExit(f"{out} was started with different arguments: {diff}")
    cfg_path.write_text(json.dumps(vars(a), indent=1))
    pool = load("train")
    if a.pool != "train":
        want = {l.strip() for l in open(a.pool) if l.strip()}
        pool = [t for t in pool if t.id in want]
    assert pool and all(t.split == "train" for t in pool), "training pool must be train-split tasks only"
    name, rev = MODELS[a.model]
    m = LocalModel(name, revision=rev)
    torch.manual_seed(a.seed)  # before inject_lora: A is initialised from the global RNG
    layers = inject_lora(m.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=a.rank, alpha=2 * a.rank)
    if a.init_adapter:
        sd = torch.load(a.init_adapter, weights_only=True)
        with torch.no_grad():
            for p, v in zip([q for l in layers for q in (l.A, l.B)], sd["lora"]):
                p.copy_(v)
    cfg = TrainConfig(lr=a.lr, group_size=a.G, prompts_per_step=a.prompts_per_step, temperature=a.temperature,
                      max_new=a.max_new, clip_high=a.clip_high, kl_beta=a.kl_beta, dynamic_sampling=a.dynamic,
                      max_resample=a.max_resample, seed=a.seed)
    env = Env()
    ver = EnvVerifier(env)
    tr = Trainer(m, layers, cfg, ver, system=SYSTEM)
    ck = out / "ckpt.pt"
    if ck.exists():
        tr.load(ck)
        print(f"resumed at step {tr.step_idx}", flush=True)
    for fn in ("log.jsonl", "samples.jsonl"):  # drop rows of steps after the checkpoint (they will be redone)
        p = out / fn
        if p.exists():
            keep = [l for l in p.open() if json.loads(l)["step"] <= tr.step_idx]
            p.write_text("".join(keep))
    # fixed task order: epoch-wise shuffles from the seed, independent of restarts
    order, e = [], 0
    while len(order) < a.steps * a.prompts_per_step:
        ids = list(range(len(pool)))
        random.Random(f"{a.seed}:{e}").shuffle(ids)
        order += ids
        e += 1
    t_start, proc = time.time(), psutil.Process()
    while tr.step_idx < a.steps:
        if (time.time() - t_start) / 3600 > a.max_hours:
            print("time budget reached", flush=True)
            break
        free = psutil.virtual_memory().available >> 20
        if free < a.min_free_mb:
            tr.save(ck)
            raise SystemExit(f"only {free} MB RAM available (< {a.min_free_mb}); checkpoint saved, stopping for OS stability")
        i0 = tr.step_idx * a.prompts_per_step
        tasks = [pool[j] for j in order[i0:i0 + a.prompts_per_step]]
        stats = tr.step(tasks)
        mi = proc.memory_info()
        stats.update({"task_ids": [t.id for t in tasks], "rss_mb": mi.rss >> 20, "avail_mb": free,
                      "verifier_executed": ver.executed, "verifier_reused": ver.reused, "wall_clock": time.time()})
        with (out / "log.jsonl").open("a") as f:
            f.write(json.dumps(stats) + "\n")
        with (out / "samples.jsonl").open("a") as f:
            for s in ver.last:
                f.write(json.dumps({"step": stats["step"], **s}) + "\n")
        print(f"step {stats['step']}: reward {stats['reward_mean']:.3f} useful {stats['useful_groups']}/{stats['groups']} "
              f"valid {stats['valid_completion_rate']:.2f} step_s {stats['step_s']:.0f} rss {stats['rss_mb']}MB", flush=True)
        if tr.step_idx % a.save_every == 0 or tr.step_idx == a.steps:
            tr.save(ck)
        if tr.step_idx % a.snap_every == 0 or tr.step_idx == a.steps:
            torch.save({"lora": [p.detach().clone() for p in tr.params], "step": tr.step_idx, "args": vars(a)},
                       out / f"adapter_step{tr.step_idx:03d}.pt")
    tr.save(ck)


if __name__ == "__main__":
    main()
