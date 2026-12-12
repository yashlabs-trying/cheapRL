"""Causal investigation of the 10/30 -> 4/30 real-model GRPO collapse.

1. Rebuild the original 8 train / 30 held-out multiple-choice tasks and freeze
   their verified labels (options are executed; timing decides `valid_fast`).
2. Reproduce the original rollout (T=0.9, 4 samples, 3 tokens, seed 1).
3. Replay the original update (AdamW lr 1e-3, 2 steps, clip 0.2, grad-clip 1.0)
   with full instrumentation, then counterfactuals on the SAME frozen rollouts:
   learning rates, EOS truncation, flipped advantages, SGD.
Every condition starts from the same LoRA initialization.
"""
from __future__ import annotations

import copy
import math
import statistics
import time

import torch

from common import save, rss_mb
from cheaprl.benchmarks.real_training import (build_mc_task, packed_grpo_loss_hf, rollout)
from cheaprl.benchmarks.tasks import build_tasks
from cheaprl.inference.model import LocalModel
from cheaprl.training.lora import inject_lora, lora_parameters
from cheaprl.training.tree_pack import Branch, pack_shared

torch.manual_seed(0)
model = LocalModel()
layers = inject_lora(model.model, rank=4, alpha=8)
params = lora_parameters(layers)
init_state = [p.detach().clone() for p in params]
tok = model.tokenizer
LET = {L: tok.encode(L, add_special_tokens=False)[0] for L in "ABCD"}
EOS = tok.eos_token_id


def restore():
    with torch.no_grad():
        for p, s in zip(params, init_state):
            p.copy_(s)


tasks = build_tasks()
dev = [t for t in tasks if t.development]
hold = [t for t in tasks if not t.development]
t0 = time.time()
train_mc = [build_mc_task(model, s, dev[(i + 7) % len(dev)], seed=i) for i, s in enumerate(dev[:8])]
held_mc = [build_mc_task(model, s, hold[(i + 5) % len(hold)], seed=100 + i) for i, s in enumerate(hold[:30])]
label_s = time.time() - t0


def label_row(t):
    return {"task": t.spec.id, "correct": t.correct,
            "valid_letters": [o.letter for o in t.options if o.valid_fast],
            "passing_letters": [o.letter for o in t.options if o.passes],
            "prompt_tokens": len(t.prompt)}


labels = {"train": [label_row(t) for t in train_mc], "heldout": [label_row(t) for t in held_mc]}


@torch.no_grad()
def first_token_logp(tasks_):
    out = []
    for t in tasks_:
        lg = model.model(input_ids=torch.tensor([t.prompt])).logits[0, -1].double()
        out.append(torch.log_softmax(lg, -1).float())
    return torch.stack(out)


def summarize(logp, tasks_, ref=None):
    p = logp.double().exp()
    ent = float(-(p * logp.double()).sum(-1).mean())
    letters = torch.stack([p[:, LET[L]] for L in "ABCD"], -1)
    greedy = [int(torch.argmax(row)) for row in logp]
    choice = [next((L for L in "ABCD" if LET[L] == g), None) for g in greedy]
    dist = {L: choice.count(L) for L in "ABCD"}
    label_succ = sum(1 for c, t in zip(choice, tasks_) if c == t.correct)
    verified = sum(1 for c, t in zip(choice, tasks_)
                   if any(o.letter == c and o.valid_fast for o in t.options))
    res = {"entropy_nats": round(ent, 4), "letter_mass": round(float(letters.sum(-1).mean()), 4),
           "mean_letter_probs": {L: round(float(letters[:, i].mean()), 4) for i, L in enumerate("ABCD")},
           "greedy_distribution": dist, "label_success": label_succ, "verified_success": verified}
    if ref is not None:
        kl = (ref.double().exp() * (ref.double() - logp.double())).sum(-1)
        res["kl_from_init_mean"] = round(float(kl.mean()), 4)
        res["kl_from_init_max"] = round(float(kl.max()), 4)
    return res


ref_held = first_token_logp(held_mc)
ref_train = first_token_logp(train_mc)
before = {"heldout": summarize(ref_held, held_mc), "train": summarize(ref_train, train_mc)}
always = {L: {"label": sum(t.correct == L for t in held_mc),
              "verified": sum(any(o.letter == L and o.valid_fast for o in t.options) for t in held_mc)}
          for L in "ABCD"}
no_valid = sum(1 for t in held_mc if not any(o.valid_fast for o in t.options))

roll = rollout(model, train_mc, samples_per_task=4, temperature=0.9, seed=1)
groups_desc = []
for g in roll["groups"]:
    groups_desc.append({"task": g["task"].spec.id,
                        "choices": [s["choice"] for s in g["samples"]],
                        "rewards": [s["reward"] for s in g["samples"]],
                        "tokens": [[tok.decode([x]) for x in s["tokens"]] for s in g["samples"]],
                        "valid_letters": [o.letter for o in g["task"].options if o.valid_fast]})
informative = sum(1 for g in groups_desc if len(set(g["rewards"])) > 1)


def truncate(tokens, lps):
    if EOS in tokens:
        k = tokens.index(EOS) + 1
        return tokens[:k], lps[:k]
    return tokens, lps


def train(lr, *, steps=2, trunc=False, flip=False, optim="adamw"):
    restore()
    opt = (torch.optim.AdamW(params, lr=lr, weight_decay=0.0) if optim == "adamw"
           else torch.optim.SGD(params, lr=lr))
    hist = []
    for step in range(steps):
        before_p = [p.detach().clone() for p in params]
        opt.zero_grad(set_to_none=True)
        used, ratios, clipped, ntoks = 0, [], 0, 0
        for g in roll["groups"]:
            rs = [s["reward"] for s in g["samples"]]
            if max(rs) == min(rs):
                continue
            used += 1
            mu, sd = statistics.mean(rs), statistics.pstdev(rs)
            advs = [(r - mu) / (sd + 1e-4) * (-1 if flip else 1) for r in rs]
            seqs = [truncate(s["tokens"], s["logprobs"]) if trunc else (s["tokens"], s["logprobs"])
                    for s in g["samples"]]
            br = [Branch(tuple(t), tuple([1] * len(t)), 1.0) for t, _ in seqs]
            batch = pack_shared(g["task"].prompt, br, dtype=torch.float32)
            olds = [torch.tensor(l, dtype=torch.float64) for _, l in seqs]
            ntok = int(batch.total_tokens)
            loss, st = packed_grpo_loss_hf(model, batch, olds, advs, 0.2, ntok_norm=ntok)
            loss.backward()
            clipped += st["clipped"]; ntoks += ntok; ratios.append(st["ratio_mean"])
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0)) if used else 0.0
        opt.step()
        upd = math.sqrt(sum(float((p.detach() - b).norm() ** 2) for p, b in zip(params, before_p)))
        hist.append({"step": step, "groups_used": used, "grad_norm_preclip": round(gn, 5),
                     "update_norm": round(upd, 6), "ratio_mean": ratios, "clip_fraction": clipped / max(1, ntoks)})
    # relative size of the learned weight change
    rel = []
    for l in layers:
        dW = (l.B @ l.A) * l.scale
        rel.append(float(dW.norm() / l.base.weight.norm()))
    return hist, {"mean_rel_dW": round(statistics.mean(rel), 6), "max_rel_dW": round(max(rel), 6)}


conditions = [
    ("original_lr1e-3", dict(lr=1e-3)),
    ("lr3e-4", dict(lr=3e-4)), ("lr1e-4", dict(lr=1e-4)), ("lr5e-5", dict(lr=5e-5)), ("lr1e-5", dict(lr=1e-5)),
    ("lr1e-3_eos_truncated", dict(lr=1e-3, trunc=True)),
    ("lr1e-3_flipped_advantages", dict(lr=1e-3, flip=True)),
    ("sgd_lr1e-3", dict(lr=1e-3, optim="sgd")),
]
results = {}
for name, kw in conditions:
    t1 = time.time()
    hist, rel = train(**kw)
    held = summarize(first_token_logp(held_mc), held_mc, ref_held)
    trn = summarize(first_token_logp(train_mc), train_mc, ref_train)
    results[name] = {"config": kw, "steps": hist, "weight_change": rel, "heldout": held, "train": trn,
                     "seconds": round(time.time() - t1, 1)}
    print(name, held["greedy_distribution"], held["verified_success"], held.get("kl_from_init_mean"), flush=True)

save("rl_collapse_diag.json", {
    "labels": labels, "label_build_seconds": round(label_s, 1),
    "heldout_no_valid_option": no_valid, "always_letter_baseline": always,
    "before": before, "rollout_groups": groups_desc, "informative_groups": informative,
    "generated_tokens": roll["generated_tokens"], "conditions": results, "peak_rss_mb": rss_mb(),
})
print("done", time.time() - t0)
