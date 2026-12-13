"""Supervised fine-tuning (LoRA) on validated TRAIN reference solutions, written in the harness action format.

Demonstration for a train task = "```bash\n<validated reference script>\n```" (one action, no prose). Before training,
every demonstration is round-tripped through the SAME harness (extract_script -> sandboxed act -> hidden verifier)
and only passing ones are kept, so the model never imitates an action that does not work.

  python scripts/phase6/sft.py roundtrip                 -> results/phase6/sft/demos.jsonl
  python scripts/phase6/sft.py train --tag sft --epochs 2 [--init_adapter PATH]

Loss: token-level cross-entropy on the response tokens only (prompt masked), including the end-of-turn token, so
the model also learns to STOP after the action. Only train-split tasks are used.
"""
from __future__ import annotations

import argparse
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

OUT = ROOT / "results" / "phase6" / "sft"


def demo_text(t) -> str:
    return "```bash\n" + t.reference.rstrip("\n") + "\n```"


def roundtrip():
    tasks = load("train")
    texts = [demo_text(t) for t in tasks]
    scripts = [extract_script(x) for x in texts]
    assert all(s is not None for s in scripts)
    env = Env()
    res = []
    for i in range(0, len(tasks), 30):
        res += env.run_scripts(tasks[i:i + 30], scripts[i:i + 30])
    OUT.mkdir(parents=True, exist_ok=True)
    kept = 0
    with (OUT / "demos.jsonl").open("w", newline="\n") as f:
        for t, x, r in zip(tasks, texts, res):
            if r["reward"] == 1.0:
                kept += 1
                f.write(json.dumps({"id": t.id, "template": t.template, "prompt": t.prompt, "response": x}) + "\n")
    print(json.dumps({"train_tasks": len(tasks), "demos_kept": kept,
                      "failed": [t.id for t, r in zip(tasks, res) if r["reward"] != 1.0]}))


def train(a):
    from cheaprl.inference.model import LocalModel
    from cheaprl.training.lora import inject_lora
    from cheaprl.training.trainer import chat_prompt
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    out = ROOT / "results" / "phase6" / "train" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    demos = [json.loads(l) for l in (OUT / "demos.jsonl").open()]
    if a.limit:
        demos = demos[:a.limit]
    name, rev = MODELS[a.model]
    m = LocalModel(name, revision=rev)
    torch.manual_seed(a.seed)
    layers = inject_lora(m.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=a.rank, alpha=2 * a.rank)
    params = [p for l in layers for p in (l.A, l.B)]
    if a.init_adapter:
        sd = torch.load(a.init_adapter, weights_only=True)
        with torch.no_grad():
            for p, v in zip(params, sd["lora"]):
                p.copy_(v)
    tok = m.tokenizer
    eot = tok.convert_tokens_to_ids("<|im_end|>")
    data = []
    for d in demos:
        p = chat_prompt(m, SYSTEM, d["prompt"])
        r = m.encode(d["response"]) + [eot]
        data.append((p, r))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = a.epochs * len(data)
    ck = out / "ckpt.pt"
    start = 0
    if ck.exists():
        sd = torch.load(ck, weights_only=True)
        with torch.no_grad():
            for p, v in zip(params, sd["lora"]):
                p.copy_(v)
        opt.load_state_dict(sd["opt"])
        start = sd["seen"]
        print(f"resumed at example {start}", flush=True)
    order = []
    for e in range(a.epochs):
        ids = list(range(len(data)))
        random.Random(f"{a.seed}:{e}").shuffle(ids)
        order += ids
    m.model.train()
    t0, proc = time.time(), psutil.Process()
    lp = out / "log.jsonl"
    if lp.exists():  # drop rows past the checkpoint (they will be redone)
        lp.write_text("".join(l for l in lp.open() if json.loads(l)["seen"] <= start))
    log = lp.open("a")
    i = start
    while i < total:
        if psutil.virtual_memory().available >> 20 < a.min_free_mb:
            torch.save({"lora": [p.detach().clone() for p in params], "opt": opt.state_dict(), "seen": i}, ck)
            raise SystemExit("low memory: checkpoint saved")
        lr = a.lr * min(1.0, (i + 1) / max(1, a.warmup)) * (0.5 * (1 + __import__("math").cos(__import__("math").pi * i / total)))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        batch = order[i:i + a.batch]
        ntok = sum(len(data[j][1]) for j in batch)
        loss_sum = 0.0
        for j in batch:
            p, r = data[j]
            ids = torch.tensor([p + r])
            # logits only for the positions that predict response tokens (full-vocab logits over a long prompt
            # would cost ~0.6 GB on CPU): the last len(r)+1 positions, minus the final one
            logits = m.model(input_ids=ids, logits_to_keep=len(r) + 1).logits[0, :-1].float()
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(r), reduction="sum") / ntok
            loss.backward()
            loss_sum += float(loss)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        i += len(batch)
        log.write(json.dumps({"seen": i, "loss_per_token": loss_sum, "grad_norm": gn, "lr": lr,
                              "rss_mb": proc.memory_info().rss >> 20, "elapsed_s": time.time() - t0}) + "\n")
        log.flush()
        if (i // a.batch) % 10 == 0 or i >= total:
            torch.save({"lora": [p.detach().clone() for p in params], "opt": opt.state_dict(), "seen": i}, str(ck) + ".tmp")
            os.replace(str(ck) + ".tmp", ck)
            print(f"seen {i}/{total} loss {loss_sum:.4f} elapsed {time.time() - t0:.0f}s", flush=True)
    m.model.eval()
    torch.save({"lora": [p.detach().clone() for p in params], "step": i, "args": vars(a)}, out / "adapter_final.pt")


if __name__ == "__main__":
    if sys.argv[1] == "roundtrip":
        roundtrip()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd"); ap.add_argument("--tag", required=True); ap.add_argument("--model", default="coder05")
        ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=1e-4)
        ap.add_argument("--batch", type=int, default=4); ap.add_argument("--rank", type=int, default=8)
        ap.add_argument("--warmup", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--limit", type=int, default=0); ap.add_argument("--init_adapter", default=None)
        ap.add_argument("--min_free_mb", type=int, default=1200)
        train(ap.parse_args())
