"""Real-model gradient equivalence: Qwen2.5-0.5B + LoRA (fp32 CPU), and an fp64 small real transformer.

Same frozen rollouts (identical token ids, rewards, advantages, old logprobs)
through three execution paths: independent, dense packed, segmented tree.
Compares loss, every LoRA gradient, the AdamW update, optimizer state, and
post-update logits/greedy predictions.
"""
from __future__ import annotations

import copy
import json
import time

import torch

from common import rss_mb, save
from cheaprl.benchmarks import agent_tasks as at
from cheaprl.inference.model import LocalModel
from cheaprl.training import agent_rl as ar
from cheaprl.training import tree_attention as ta
from cheaprl.training.grpo_hf import GroupData, group_advantages, independent_grpo_loss, packed_grpo_loss
from cheaprl.training.lora import inject_lora, lora_parameters


def snapshot(params):
    return [p.detach().clone() for p in params]


def load_into(params, vals):
    with torch.no_grad():
        for p, v in zip(params, vals):
            p.copy_(v)


def main():
    torch.manual_seed(0)
    model = LocalModel()
    layers = inject_lora(model.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=8, alpha=16)
    ta.register()
    params = lora_parameters(layers)
    with torch.no_grad():  # nonzero B so every A and B receives gradient
        for l in layers:
            l.B.normal_(0, 2e-3)
    init = snapshot(params)
    ver = ar.Verifier()
    suite = at.build_suite({"train": 48, "dev": 8, "test": 16})
    # real rollouts with mixed rewards (one per family)
    groups = []
    for task in suite["train"]:
        if len(groups) >= 3:
            break
        if any(g[1].family == task.family for g in groups):
            continue
        prompt = ar.episode_prompt(model, ver, task)
        toks, lps, _ = ar.sample_group(model, prompt, 8, temperature=1.0, max_new=ar.MAX_NEW[task.family], seed=7)
        rs = [1.0 if ver(task, ar.answer_text(task.family, model.decode(t)))["ok"] else 0.0 for t in toks]
        adv = group_advantages(rs) or [(-1.0) ** i for i in range(8)]  # keep signal even if uniform
        groups.append((GroupData(tuple(prompt), [tuple(t) for t in toks], [tuple([1] * len(t)) for t in toks],
                                 [torch.tensor(l, dtype=torch.float64) for l in lps], adv), task))
    gds = [g for g, _ in groups]
    ntok = sum(g.ntok() for g in gds)
    probe = [ar.episode_prompt(model, ver, t) for t in suite["dev"][:6]]

    results = {}
    for mode in ("independent", "dense", "tree"):
        load_into(params, init)
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
        opt.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        loss_total = 0.0
        for gd in gds:
            if mode == "independent":
                loss, st = independent_grpo_loss(model.model, [gd], temperature=1.0, ntok_norm=ntok)
            else:
                loss, st = packed_grpo_loss(model.model, gd, mode=mode, temperature=1.0, ntok_norm=ntok,
                                            pad_id=model.tokenizer.pad_token_id)
            loss.backward()
            loss_total += float(loss)
        dt = time.perf_counter() - t0
        grads = [p.grad.detach().clone() for p in params]
        opt.step()
        after = snapshot(params)
        state = [opt.state[p]["exp_avg"].clone() for p in params]
        with torch.no_grad():
            logits = [model.model(input_ids=torch.tensor([pr])).logits[0, -1] for pr in probe]
        results[mode] = {"loss": loss_total, "grads": grads, "after": after, "state": state,
                         "logits": logits, "seconds": dt}
        print(mode, loss_total, round(dt, 2), flush=True)

    ref = results["independent"]
    out = {"groups": [{"family": t.family, "G": len(g.responses), "prompt_tokens": len(g.prefix),
                       "response_tokens": [len(r) for r in g.responses], "advantages": g.advantages}
                      for g, t in groups],
           "lora_params": sum(p.numel() for p in params)}
    for mode in ("dense", "tree"):
        r = results[mode]
        gmax = max(float((a - b).abs().max()) for a, b in zip(ref["grads"], r["grads"]))
        gnorm = float(torch.cat([g.flatten() for g in ref["grads"]]).norm())
        gdiff = float(torch.cat([(a - b).flatten() for a, b in zip(ref["grads"], r["grads"])]).norm())
        out[mode] = {
            "loss_ref": ref["loss"], "loss": r["loss"], "loss_abs_diff": abs(ref["loss"] - r["loss"]),
            "grad_max_abs": gmax, "grad_rel_l2": gdiff / gnorm, "ref_grad_norm": gnorm,
            "param_update_max_abs_diff": max(float((a - b).abs().max()) for a, b in zip(ref["after"], r["after"])),
            "adam_exp_avg_max_abs_diff": max(float((a - b).abs().max()) for a, b in zip(ref["state"], r["state"])),
            "post_update_logit_max_abs_diff": max(float((a - b).abs().max()) for a, b in zip(ref["logits"], r["logits"])),
            "post_update_greedy_equal": [int(a.argmax()) == int(b.argmax()) for a, b in zip(ref["logits"], r["logits"])],
            "seconds": r["seconds"], "ref_seconds": ref["seconds"],
        }
        print(mode, json.dumps({k: v for k, v in out[mode].items() if k != "post_update_greedy_equal"}), flush=True)
    out["peak_rss_mb"] = rss_mb()
    save("real_grad_equiv.json", out)


if __name__ == "__main__":
    main()
