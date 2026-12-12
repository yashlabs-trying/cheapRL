"""GRPO for HuggingFace causal LMs: one objective, three execution paths.

Objective (per token t of response i in group g, mask m):

    r      = exp(logp_theta(t) - logp_behavior(t))           (temperature-consistent)
    J      = sum_g sum_i sum_t m * min(r A_i, clip(r, 1-eps_lo, 1+eps_hi) A_i) / N_tok
    loss   = -J  (+ beta * k3-KL to the frozen base policy, optional)

`logp` is always computed from logits / T, the distribution the rollout
sampled from, so the first-step ratio is exactly 1 and the importance weights
are those of the behavior policy (the frozen-baseline code logged T=1
probabilities while sampling at T=0.9).

Execution paths, which must give the same loss and gradients:
  * `independent`: one forward per (prompt + response) -- the reference;
  * `dense`      : packed tree with a dense (T, T) additive mask;
  * `tree`       : packed tree with segmented attention (no dense mask).

Logits are only computed at positions that predict response tokens
(lm_head is ~27% of Qwen2.5-0.5B per-token FLOPs; prefix logits are unused).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from .tree_pack import Branch, PackedBatch, pack_shared


@dataclass
class GroupData:
    prefix: tuple[int, ...]
    responses: list[tuple[int, ...]]
    masks: list[tuple[int, ...]]
    old_logprobs: list[torch.Tensor]
    advantages: list[float]
    ref_logprobs: Optional[list[torch.Tensor]] = None  # base policy, for the optional KL term

    def ntok(self) -> int:
        return int(sum(sum(m) for m in self.masks))

    def branches(self) -> list[Branch]:
        return [Branch(tuple(r), tuple(m), 1.0) for r, m in zip(self.responses, self.masks)]


def group_advantages(rewards: list[float], *, scale_by_std: bool = True, eps: float = 1e-4) -> Optional[list[float]]:
    """Group-relative advantages; None for a zero-variance group (no signal)."""
    n = len(rewards)
    if n < 2:
        return None
    mu = sum(rewards) / n
    var = sum((r - mu) ** 2 for r in rewards) / n
    if var < 1e-12:
        return None
    sd = var ** 0.5
    return [(r - mu) / (sd + eps) if scale_by_std else (r - mu) for r in rewards]


def _token_logprobs(lm_head, hidden: torch.Tensor, targets: torch.Tensor, temperature: float) -> torch.Tensor:
    logits = lm_head(hidden)
    if logits.dtype != torch.float64:
        logits = logits.float()
    logits = logits / temperature
    return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)


def _objective(new_lps: list[torch.Tensor], gd: GroupData, clip: float, clip_high: Optional[float],
               ntok_norm: float, kl_beta: float) -> tuple[torch.Tensor, dict]:
    hi = clip if clip_high is None else clip_high
    total = new_lps[0].new_zeros(())
    clipped, ntok, ratios, kl_sum = 0, 0, [], 0.0
    for i, (lp, old, adv, m) in enumerate(zip(new_lps, gd.old_logprobs, gd.advantages, gd.masks)):
        mask = torch.tensor(m, dtype=lp.dtype)
        ratio = torch.exp(lp - old.to(lp.dtype))
        sur = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + hi) * adv)
        total = total - (sur * mask).sum() / ntok_norm
        if kl_beta and gd.ref_logprobs is not None:
            d = gd.ref_logprobs[i].to(lp.dtype) - lp
            k3 = torch.exp(d) - d - 1
            total = total + kl_beta * (k3 * mask).sum() / ntok_norm
            kl_sum += float((k3.detach() * mask).sum())
        with torch.no_grad():
            r = ratio.detach()
            clipped += int((((r < 1 - clip) | (r > 1 + hi)).to(mask.dtype) * mask).sum())
            ntok += int(mask.sum())
            ratios.append(r)
    return total, {"clipped": clipped, "tokens": ntok, "kl_sum": kl_sum,
                   "ratio_max": float(torch.cat(ratios).max()), "ratio_min": float(torch.cat(ratios).min())}


def independent_grpo_loss(model, groups: list[GroupData], *, clip: float = 0.2, clip_high: Optional[float] = None,
                          temperature: float = 1.0, ntok_norm: Optional[float] = None, kl_beta: float = 0.0,
                          backward: bool = False):
    """Reference path: every response is its own forward pass over prompt + response."""
    ntok_norm = ntok_norm or sum(g.ntok() for g in groups)
    total, stats = None, {"clipped": 0, "tokens": 0, "kl_sum": 0.0}
    for gd in groups:
        lps = []
        P = len(gd.prefix)
        for resp in gd.responses:
            ids = torch.tensor([list(gd.prefix) + list(resp)])
            h = model.model(input_ids=ids).last_hidden_state[0, P - 1:P - 1 + len(resp)]
            lps.append(_token_logprobs(model.lm_head, h, torch.tensor(resp), temperature))
        loss, st = _objective(lps, gd, clip, clip_high, ntok_norm, kl_beta)
        if backward:
            loss.backward()
            loss = loss.detach()
        total = loss if total is None else total + loss
        for k in stats:
            stats[k] += st[k]
    return total, stats


def packed_logprobs(model, batch: PackedBatch, *, mode: str, temperature: float, layout=None) -> list[torch.Tensor]:
    if mode == "dense":
        hidden = model.model(input_ids=batch.input_ids, attention_mask=batch.attn_bias,
                             position_ids=batch.positions).last_hidden_state[0]
    elif mode == "tree":
        from .tree_attention import tree_hidden
        hidden = tree_hidden(model, batch, layout)[0]
    else:
        raise ValueError(mode)
    p = batch.prefix_len
    # gather every predicting position once, then one lm_head call
    pos, tgt, spans = [], [], []
    for i, (s, e) in enumerate(batch.slices):
        start = len(pos)
        pos.append(p - 1); tgt.append(batch.first_targets[i])
        pos.extend(range(s, e - 1)); tgt.extend(batch.input_ids[0, s + 1:e].tolist())
        spans.append((start, len(pos)))
    lp = _token_logprobs(model.lm_head, hidden[torch.tensor(pos)], torch.tensor(tgt), temperature)
    return [lp[a:b] for a, b in spans]


DENSE_MASK_BUDGET = 256 * 2**20  # bytes for the fp32 T x T additive mask


def choose_mode(gd: GroupData, budget: int = DENSE_MASK_BUDGET) -> str:
    """Dense packed attention is faster on CPU at every size measured (TREE_ATTENTION_RESULTS.md);
    the segmented tree path is used only when the O(T^2) dense mask would exceed the memory budget."""
    T = len(gd.prefix) + sum(len(r) for r in gd.responses)
    return "dense" if 4 * T * T <= budget else "tree"


def packed_grpo_loss(model, gd: GroupData, *, mode: str = "auto", clip: float = 0.2,
                     clip_high: Optional[float] = None, temperature: float = 1.0,
                     ntok_norm: Optional[float] = None, kl_beta: float = 0.0, pad_id: int = 0):
    """Shared-prefix path: the prompt is processed once for the whole group."""
    if mode == "auto":
        mode = choose_mode(gd)
    if mode == "tree":
        from .tree_attention import pack_tree
        batch, layout = pack_tree(gd.prefix, gd.branches(), pad_id)
        lps = packed_logprobs(model, batch, mode="tree", temperature=temperature, layout=layout)
        lps = [lp[:len(r)] for lp, r in zip(lps, gd.responses)]
    else:
        dtype = next(model.parameters()).dtype
        batch = pack_shared(gd.prefix, gd.branches(), dtype=dtype)
        lps = packed_logprobs(model, batch, mode="dense", temperature=temperature)
    return _objective(lps, gd, clip, clip_high, ntok_norm or gd.ntok(), kl_beta)
