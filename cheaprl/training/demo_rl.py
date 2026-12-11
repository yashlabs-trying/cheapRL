"""End-to-end GRPO learning on a small controllable task.

Task: given a two-token prompt, generate a four-token target sequence. Reward is
the fraction of positions that match. Rollouts are sampled from the current
policy; old logprobs are the exact sampled logprobs (logged, not recomputed);
advantages are group-relative; the update uses the packed shared-prefix tree.

This is a synthetic learning qualification, not evidence about a large model.
It exists to prove that the training path can change a policy in the intended
direction when the reward signal is learnable.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .grpo import advantages
from .tiny_model import TinyConfig, TinyGPT
from .tree_pack import Branch, pack_shared, packed_grpo_loss


def target_for(prefix: tuple[int, ...], length: int, vocab: int) -> tuple[int, ...]:
    # deterministic, learnable mapping with no shortcut in the prompt
    x = (prefix[0] * 7 + prefix[1] * 13) % vocab
    return tuple((x + 3 * (i + 1)) % vocab for i in range(length))


def response_logprobs(model: TinyGPT, prefix: tuple[int, ...], response: tuple[int, ...]) -> torch.Tensor:
    ids = torch.tensor([list(prefix) + list(response)])
    with torch.no_grad():
        logits = model(ids)
    logp = torch.log_softmax(logits[0].double(), -1)
    p = len(prefix)
    boundary = logp[p - 1, response[0]]
    body = logp[p:p + len(response) - 1, :].gather(
        -1, torch.tensor(list(response[1:])).unsqueeze(-1)).squeeze(-1)
    return torch.cat([boundary.reshape(1), body])


def sample(model: TinyGPT, prefix: tuple[int, ...], length: int, *, temperature: float = 1.0,
           gen: torch.Generator | None = None) -> tuple[tuple[int, ...], torch.Tensor]:
    ids = list(prefix)
    toks, lps = [], []
    with torch.no_grad():
        for _ in range(length):
            logits = model(torch.tensor([ids]))
            logp = torch.log_softmax(logits[0, -1].double(), -1)
            if temperature <= 0:
                tok = int(torch.argmax(logp))
            else:
                probs = torch.softmax(logp / temperature, -1)
                tok = int(torch.multinomial(probs, 1, generator=gen))
            toks.append(tok)
            lps.append(logp[tok])
            ids.append(tok)
    return tuple(toks), torch.stack(lps)


def greedy(model: TinyGPT, prefix: tuple[int, ...], length: int) -> tuple[int, ...]:
    return sample(model, prefix, length, temperature=0.0)[0]


def evaluate(model: TinyGPT, prompts: list[tuple[int, ...]], length: int, vocab: int) -> dict:
    exact = 0
    tok_acc = 0.0
    for p in prompts:
        out = greedy(model, p, length)
        tgt = target_for(p, length, vocab)
        hit = sum(int(a == b) for a, b in zip(out, tgt))
        tok_acc += hit / length
        exact += int(hit == length)
    n = len(prompts)
    return {"n": n, "exact": exact, "exact_rate": exact / n, "token_accuracy": tok_acc / n}


def run(seed: int = 0, *, steps: int = 200, group_size: int = 16, length: int = 2,
        vocab: int = 8, lr: float = 5e-3, out_path: str = "results/tiny_rl.json") -> dict:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    cfg = TinyConfig(vocab=vocab, dim=64, layers=2, heads=4, max_len=32)
    model = TinyGPT(cfg).double()
    prompts = [(i % (vocab - 2) + 1, (i * 5) % (vocab - 2) + 1) for i in range(32)]
    train_prompts, held_prompts = prompts[:20], prompts[20:]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    before = evaluate(model, held_prompts, length, vocab)
    curve = []
    t0 = time.time()
    for step in range(steps):
        p = train_prompts[step % len(train_prompts)]
        tgt = target_for(p, length, vocab)
        sampled = [sample(model, p, length, temperature=1.0, gen=gen) for _ in range(group_size)]
        rewards = [sum(int(a == b) for a, b in zip(toks, tgt)) / length for toks, _ in sampled]
        adv = advantages(type("G", (), {"rewards": rewards, "samples": sampled})())
        if adv is None:
            curve.append({"step": step, "reward": statistics.mean(rewards), "skipped": True})
            continue
        branches = [Branch(toks, tuple([1] * length), 1.0) for toks, _ in sampled]
        batch = pack_shared(p, branches)
        olds = [lps for _, lps in sampled]
        opt.zero_grad(set_to_none=True)
        loss = packed_grpo_loss(model, batch, olds, adv, 0.2)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        curve.append({"step": step, "reward": statistics.mean(rewards), "loss": float(loss.item()),
                      "grad_norm": gn, "skipped": False})
    after = evaluate(model, held_prompts, length, vocab)
    train_eval = evaluate(model, train_prompts, length, vocab)
    out = {
        "seed": seed, "steps": steps, "group_size": group_size, "length": length,
        "before": before, "after": after, "train_after": train_eval,
        "first20_reward": statistics.mean(c["reward"] for c in curve[:20]),
        "last20_reward": statistics.mean(c["reward"] for c in curve[-20:]),
        "skipped_steps": sum(1 for c in curve if c.get("skipped")),
        "elapsed_s": round(time.time() - t0, 2),
        "curve": curve,
    }
    from pathlib import Path
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: v for k, v in r.items() if k != "curve"}, indent=1))
