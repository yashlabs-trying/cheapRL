"""Real-model qualification: 30 multiple-choice engineering tasks, then GRPO.

Part 1 (evaluation): 30 held-out tasks are presented as four code options. The
model must choose the option that is both correct and faster. Chosen options are
executed in isolation; success is verified, not assumed.

Part 2 (training): 8 development prompts are rolled out 4 times each at
temperature 0.9; rewards come from the verified option, advantages are
group-relative, and a real LoRA GRPO update is applied to Qwen2.5-0.5B on CPU.
The held-out set is re-evaluated after the update. If held-out success does not
improve, the report says so.

All inference is local and free. No paid API is used.
"""

from __future__ import annotations

import json
import random
import re
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from ..benchmarks.runner import check_script, materialize, run_check
from ..benchmarks.tasks import TaskSpec, build_tasks
from ..inference.model import LocalModel
from ..training.grpo import advantages
from ..training.lora import inject_lora, lora_parameters, set_lora_enabled
from ..training.tree_pack import Branch, pack_shared

LETTERS = "ABCD"


@dataclass
class Option:
    letter: str
    source: str
    passes: bool
    seconds: float | None
    valid_fast: bool


@dataclass
class MCTask:
    spec: TaskSpec
    options: list[Option]
    prompt: list[int]
    correct: str
    baseline_seconds: float | None


def _evaluate_option(spec: TaskSpec, src: str) -> tuple[bool, float | None]:
    with tempfile.TemporaryDirectory() as d:
        ws = Path(d)
        materialize(spec, src, ws)
        r = run_check(ws)
    return bool(r.get("ok")), r.get("seconds")


def build_mc_task(model: LocalModel, spec: TaskSpec, distractor: TaskSpec, *, seed: int = 0,
                  verify: bool = True) -> MCTask:
    rng = random.Random(seed)
    broken = "def f(:\n    pass\n"
    options = [
        Option("A", spec.fast, False, None, False),
        Option("B", spec.slow, False, None, False),
        Option("C", broken, False, None, False),
        Option("D", distractor.fast, False, None, False),
    ]
    rng.shuffle(options)
    for i, o in enumerate(options):
        o.letter = LETTERS[i]  # positions are randomized independently of identity
    base_ok, base_s = _evaluate_option(spec, spec.slow)
    for opt in options:
        if verify:
            ok, secs = _evaluate_option(spec, opt.source)
            opt.passes, opt.seconds = ok, secs
            threshold = spec.threshold if base_s else 1.0
            opt.valid_fast = bool(ok and secs is not None and base_s is not None
                                  and base_s / max(secs, 1e-9) >= threshold)
    valid = [o for o in options if o.valid_fast]
    correct = valid[0].letter if valid else None  # no silent "A" fallback
    body = re.sub(r"\n{2,}", "\n\n", spec.slow.strip())
    opts_text = "\n\n".join(f"{o.letter}) {o.source.strip()}" for o in options)
    messages = [
        {"role": "system", "content": (
            "You are a senior Python performance engineer. Select the option that is both "
            "correct and faster than the original. Do not explain. Reply with one letter A, B, C, or D."
        )},
        {"role": "user", "content": (
            f"Original implementation:\n{body}\n\nOptions:\n{opts_text}\n\nWhich option is correct and faster?"
        )},
    ]
    prompt = model.apply_chat_template(messages)
    return MCTask(spec, options, prompt, correct, base_s)


def parse_letter(text: str) -> str | None:
    m = re.search(r"\b([ABCD])\b", text)
    return m.group(1) if m else None


def evaluate(model: LocalModel, tasks: list[MCTask], *, max_new_tokens: int = 3) -> dict:
    rows = []
    for t in tasks:
        toks, lps, secs, computed = model.generate(t.prompt, max_new_tokens=max_new_tokens, temperature=0.0)
        text = model.decode(toks)
        choice = parse_letter(text)
        valid = next((o for o in t.options if o.letter == choice), None)
        rows.append({
            "task": t.spec.id, "choice": choice, "correct_letter": t.correct,
            "success": bool(valid and valid.valid_fast),  # verified execution only
            "reward_verified": bool(valid and valid.valid_fast) or bool(choice and choice == t.correct),
            "generated": text.strip()[:40], "tokens": len(toks), "computed_tokens": computed,
            "seconds": round(secs, 4),
        })
    succ = sum(r["success"] for r in rows)
    chosen = [r["choice"] for r in rows]
    dist = {L: chosen.count(L) for L in LETTERS}
    return {"tasks": len(rows), "success": succ, "success_rate": succ / len(rows) if rows else 0.0,
            "choice_distribution": dist, "rows": rows,
            "mean_seconds": statistics.mean(r["seconds"] for r in rows) if rows else None,
            "mean_computed_tokens": statistics.mean(r["computed_tokens"] for r in rows) if rows else None}


def response_logprobs_real(model: LocalModel, prompt: list[int], response: list[int],
                           temperature: float = 1.0) -> torch.Tensor:
    ids = torch.tensor([prompt + response], dtype=torch.long)
    logits, _past, _dt = model.prefill(ids)
    logp = torch.log_softmax(logits[0].double() / temperature, -1)
    p = len(prompt)
    boundary = logp[p - 1, response[0]]
    body = logp[p:p + len(response) - 1, :].gather(
        -1, torch.tensor(response[1:], dtype=torch.long).unsqueeze(-1)).squeeze(-1)
    return torch.cat([boundary.reshape(1), body])



def packed_grpo_loss_hf(model, batch, old_logprobs, advs, clip: float = 0.2, *, ntok_norm: int | None = None,
                        temperature: float = 1.0):
    """GRPO on the packed tree for a HuggingFace model (float32)."""
    logits = model.model(input_ids=batch.input_ids, attention_mask=batch.attn_bias,
                         position_ids=batch.positions).logits.double() / temperature
    logp = torch.log_softmax(logits, -1)
    p = batch.prefix_len
    boundary = logp[0, p - 1]
    total = logits.new_zeros(())
    clipped = 0
    ratios = []
    for i, ((s, e), adv, old) in enumerate(zip(batch.slices, advs, old_logprobs)):
        b_lp = boundary.gather(-1, torch.tensor([batch.first_targets[i]])).squeeze()
        body_tgt = batch.input_ids[0, s + 1:e]
        body_lp = logp[0, s:e - 1, :].gather(-1, body_tgt.unsqueeze(-1)).squeeze(-1)
        new_lp = torch.cat([b_lp.reshape(1), body_lp])[: len(old)]
        mask = torch.tensor([batch.first_masks[i]] + list(batch.loss_mask[0, s:e - 1].tolist()),
                            dtype=torch.float64)
        ratio = torch.exp(new_lp - old.double())
        sur = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
        total = total + (-(sur * mask).sum() / (ntok_norm or max(1, int(batch.total_tokens))))
        ratios.append(ratio.detach())
        clipped += int((((ratio - 1).abs() > clip) * mask).sum())
    return total, {"clipped": clipped,
                   "ratio_mean": float(torch.cat(ratios).mean()) if ratios else 0.0}

def rollout(model: LocalModel, tasks: list[MCTask], *, samples_per_task: int = 4, temperature: float = 0.9,
            max_new_tokens: int = 3, seed: int = 0) -> dict:
    rng = torch.Generator().manual_seed(seed)
    groups = []
    all_lps = []
    for t in tasks:
        samples = []
        for _ in range(samples_per_task):
            toks, lps, secs, computed = model.generate(t.prompt, max_new_tokens=max_new_tokens,
                                                       temperature=temperature, rng=rng)
            text = model.decode(toks)
            choice = parse_letter(text)
            opt = next((o for o in t.options if o.letter == choice), None)
            reward = 1.0 if (opt is not None and opt.valid_fast) else 0.0
            samples.append({"tokens": toks, "logprobs": lps, "reward": reward, "choice": choice})
            all_lps.append(len(lps))
        groups.append({"task": t, "samples": samples})
    return {"groups": groups, "generated_tokens": sum(all_lps)}


def train_grpo(model: LocalModel, groups: list[dict], layers, *, steps: int = 2, lr: float = 1e-3,
               clip: float = 0.2) -> dict:
    opt = torch.optim.AdamW(lora_parameters(layers), lr=lr, weight_decay=0.0)
    history = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        ntok_total = 0
        used_groups = 0
        t0 = time.perf_counter()
        for g in groups:
            t: MCTask = g["task"]
            rs = [s["reward"] for s in g["samples"]]
            if len(rs) < 2 or max(rs) == min(rs):
                continue
            used_groups += 1
            mu, sd = statistics.mean(rs), statistics.pstdev(rs)
            advs = [(r - mu) / (sd + 1e-4) for r in rs]
            whole = [Branch(tuple(s["tokens"]), tuple([1] * len(s["tokens"])), 1.0) for s in g["samples"]]
            batch = pack_shared(t.prompt, whole, dtype=torch.float32)
            olds = [torch.tensor(s["logprobs"], dtype=torch.float64) for s in g["samples"]]
            ntok = int(batch.total_tokens)
            loss, _stats = packed_grpo_loss_hf(model, batch, olds, advs, clip, ntok_norm=ntok, temperature=0.9)
            loss.backward()
            total_loss += float(loss.item())
            ntok_total += ntok
        gn = torch.nn.utils.clip_grad_norm_(lora_parameters(layers), 1.0).item()
        opt.step()
        history.append({"step": step, "loss": total_loss / max(1, used_groups),
                        "grad_norm": gn, "groups": used_groups, "tokens": ntok_total,
                        "seconds": round(time.perf_counter() - t0, 2)})
    return {"steps": history, "lr": lr, "clip": clip}


def main(out_path: str = "results/real_training.json", *, train_tasks: int = 8,
         heldout_tasks: int = 30, steps: int = 2) -> dict:
    tasks = build_tasks()
    dev = [t for t in tasks if t.development]
    hold = [t for t in tasks if not t.development]
    model = LocalModel()
    layers = inject_lora(model.model, rank=4, alpha=8)
    t0 = time.time()
    train_specs = dev[:train_tasks]
    held_specs = hold[:heldout_tasks]
    train_mc = [build_mc_task(model, s, dev[(i + 7) % len(dev)], seed=i) for i, s in enumerate(train_specs)]
    held_mc = [build_mc_task(model, s, hold[(i + 5) % len(hold)], seed=100 + i) for i, s in enumerate(held_specs)]

    before = evaluate(model, held_mc)
    roll = rollout(model, train_mc, samples_per_task=4, temperature=0.9, seed=1)
    logged = []
    for g in roll["groups"]:
        for s in g["samples"]:
            if s["logprobs"]:
                logged.append(float(sum(s["logprobs"]) / len(s["logprobs"])))
    # verify logged logprobs against a recomputation on the same weights
    verify = []
    for g in roll["groups"][:4]:
        for s in g["samples"][:1]:
            if not s["tokens"]:
                continue
            lp = response_logprobs_real(model, g["task"].prompt, s["tokens"], temperature=0.9)
            verify.append(float((lp - torch.tensor(s["logprobs"], dtype=torch.float64)).abs().max()))
    train = train_grpo(model, roll["groups"], layers, steps=steps)
    after = evaluate(model, held_mc)
    train_acc = evaluate(model, train_mc)
    out = {
        "model": model.info.__dict__,
        "train_tasks": len(train_mc), "heldout_tasks": len(held_mc),
        "rollout_seconds": round(time.time() - t0, 2),
        "rollout": {"generated_tokens": roll["generated_tokens"],
                    "mean_reward": statistics.mean([s["reward"] for g in roll["groups"] for s in g["samples"]]),
                    "nonzero_reward_fraction": sum(1 for g in roll["groups"] for s in g["samples"] if s["reward"] > 0) /
                    max(1, sum(len(g["samples"]) for g in roll["groups"]))},
        "logged_logprob_max_error": max(verify) if verify else None,
        "before_heldout": {k: before[k] for k in ("tasks", "success", "success_rate", "choice_distribution")},
        "after_heldout": {k: after[k] for k in ("tasks", "success", "success_rate", "choice_distribution")},
        "train_accuracy_after": {k: train_acc[k] for k in ("success", "success_rate")},
        "training": train,
        "before_rows": before["rows"], "after_rows": after["rows"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n_hold = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    print(json.dumps({k: v for k, v in main(train_tasks=n_train, heldout_tasks=n_hold, steps=steps).items()
                      if k in ("before_heldout", "after_heldout", "training", "rollout",
                               "logged_logprob_max_error", "elapsed_s")}, indent=1))
