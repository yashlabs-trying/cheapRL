"""Tree-packed training: share the prefix, keep the objective identical.

A group of branches with a shared prompt prefix is packed into one sequence:

    [ prefix | response_1 | response_2 | ... | response_N ]

with a block-structured attention bias:
  * prefix queries attend causally to the prefix;
  * branch i queries attend to the whole prefix and causally to branch i;
  * no branch i query ever attends to branch j.

Token positions restart at len(prefix) for every response, so positional
encoding is identical to independent training.

The objective needs one extra detail to be exactly equivalent: the first
response token is predicted by the *last prefix position*, which is shared.
That boundary term is computed from the shared prefix logits once and summed
over branches, which is exactly what N independent forwards would accumulate.
All other response tokens are predicted inside their own branch segment.

Loss is the weighted sum of per-branch mean NLLs over the supervised response
tokens. `gradient_equivalence` proves the packed path against the independent
path in float64.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Iterable, Optional

import torch
import torch.nn.functional as F

from .tiny_model import TinyGPT, TinyConfig


@dataclass
class Branch:
    suffix: tuple[int, ...]
    loss_mask: Optional[tuple[int, ...]] = None  # aligned with the whole response
    weight: float = 1.0

    def mask(self) -> tuple[int, ...]:
        if self.loss_mask is None:
            return tuple([1] * len(self.suffix))
        if len(self.loss_mask) != len(self.suffix):
            raise ValueError("loss_mask must align with suffix")
        return tuple(self.loss_mask)


@dataclass
class PackedBatch:
    input_ids: torch.Tensor
    target_ids: torch.Tensor
    loss_mask: torch.Tensor
    attn_bias: torch.Tensor
    positions: torch.Tensor
    slices: list[tuple[int, int]]
    weights: list[float]
    prefix_len: int
    first_targets: list[int]
    first_masks: list[float]

    @property
    def total_tokens(self) -> int:
        return int(self.loss_mask.sum() + sum(self.first_masks))

    def branch_tokens(self, i: int) -> float:
        s, e = self.slices[i]
        return float(self.loss_mask[0, s:e].sum() + self.first_masks[i])


def pack_shared(prefix: Iterable[int], branches: list[Branch], *, dtype=torch.float64,
                build_mask: bool = True) -> PackedBatch:
    prefix = tuple(prefix)
    if not branches:
        raise ValueError("no branches")
    seq: list[int] = list(prefix)
    slices: list[tuple[int, int]] = []
    for b in branches:
        s = len(seq)
        seq.extend(b.suffix)
        slices.append((s, s + len(b.suffix)))
    total = len(seq)
    p = len(prefix)
    ids = torch.tensor([seq], dtype=torch.long)
    targets = torch.zeros_like(ids)
    targets[0, :-1] = ids[0, 1:]
    loss_mask = torch.zeros(1, total, dtype=torch.float64)
    positions = torch.zeros(1, total, dtype=torch.long)
    positions[0, :p] = torch.arange(p)
    minv = torch.finfo(dtype).min
    # the dense (T, T) mask is O(T^2) memory; segmented tree attention skips it
    bias = torch.full((1, 1, total, total), minv, dtype=dtype) if build_mask else None
    idx = torch.arange(total)
    qi, ki = idx[:p].unsqueeze(1), idx[:p].unsqueeze(0)
    if build_mask:
        bias[0, 0, :p, :p][ki <= qi] = 0.0
    first_targets: list[int] = []
    first_masks: list[float] = []
    for (s, e), b in zip(slices, branches):
        positions[0, s:e] = torch.arange(p, p + (e - s))
        m = b.mask()
        # position s + k predicts response token k+1, for k = 0 .. M-2
        if e - s >= 2:
            loss_mask[0, s:e - 1] = torch.tensor(m[1:], dtype=torch.float64)
        # response token 0 is predicted by the shared last prefix position
        first_targets.append(int(b.suffix[0]))
        first_masks.append(float(m[0]))
        if build_mask:
            bias[0, 0, s:e, :p] = 0.0
            sub_q = idx[s:e].unsqueeze(1)
            sub_k = idx[s:e].unsqueeze(0)
            bias[0, 0, s:e, s:e][sub_k <= sub_q] = 0.0
    return PackedBatch(ids, targets, loss_mask, bias, positions, slices,
                       [b.weight for b in branches], p, first_targets, first_masks)


def _per_position_nll(model: TinyGPT, batch: PackedBatch, *, grad: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        logits = model(batch.input_ids, attn_bias=batch.attn_bias, positions=batch.positions)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).double(),
                              batch.target_ids.reshape(-1), reduction="none").view(batch.target_ids.shape)
    return logits, nll


def packed_loss(model: TinyGPT, batch: PackedBatch, *, reduction: str = "weighted_mean") -> torch.Tensor:
    logits, nll = _per_position_nll(model, batch)
    p = batch.prefix_len
    boundary_logits = logits[0, p - 1].double()
    losses = []
    for i, (s, e) in enumerate(batch.slices):
        bce = F.cross_entropy(boundary_logits.unsqueeze(0), torch.tensor([batch.first_targets[i]]),
                              reduction="none") * batch.first_masks[i]
        body = (nll[0, s:e] * batch.loss_mask[0, s:e]).sum()
        denom = max(1.0, batch.branch_tokens(i))
        losses.append((bce.sum() + body) / denom)
    if reduction == "weighted_mean":
        wsum = max(1e-12, sum(abs(w) for w in batch.weights))
        return sum(w * l for w, l in zip(batch.weights, losses)) / wsum
    if reduction == "weighted_sum":
        return sum(w * l for w, l in zip(batch.weights, losses))
    if reduction == "branch_losses":
        return torch.stack(losses)
    raise ValueError(reduction)


def packed_grpo_loss(model: TinyGPT, batch: PackedBatch, old_logprobs: list[torch.Tensor],
                     advantages: list[float], clip: float = 0.2, *,
                     ntok_norm: Optional[int] = None, return_stats: bool = False):
    logits = model(batch.input_ids, attn_bias=batch.attn_bias, positions=batch.positions)
    logp = torch.log_softmax(logits.double(), -1)
    p = batch.prefix_len
    boundary = logp[0, p - 1]
    total = logits.new_zeros(())
    ratios, clipped = [], 0
    for i, ((s, e), adv, old) in enumerate(zip(batch.slices, advantages, old_logprobs)):
        # full response logprobs: boundary token then body tokens
        b_lp = boundary.gather(-1, torch.tensor([batch.first_targets[i]])).squeeze()
        body_tgt = batch.input_ids[0, s + 1:e]
        body_lp = logp[0, s:e - 1, :].gather(-1, body_tgt.unsqueeze(-1)).squeeze(-1)
        new_lp = torch.cat([b_lp.reshape(1), body_lp])[: len(old)]
        mask = torch.tensor([batch.first_masks[i]] + list(batch.loss_mask[0, s:e - 1].tolist()),
                            dtype=torch.float64)
        ratio = torch.exp(new_lp - old)
        sur = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
        denom = ntok_norm or max(1, int(batch.total_tokens))
        total = total + (-(sur * mask).sum() / denom)
        ratios.append(ratio.detach())
        clipped += int((((ratio - 1).abs() > clip) * mask).sum())
    if return_stats:
        return total, {"clipped": clipped, "ratio_mean": float(torch.cat(ratios).mean()) if ratios else 0.0}
    return total


def independent_gradients(model: TinyGPT, prefix: tuple[int, ...], branches: list[Branch], *,
                          dtype=torch.float64) -> tuple[float, dict[str, torch.Tensor], list[torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    loss_sum = 0.0
    logits_list = []
    L = len(prefix)
    for b in branches:
        ids = torch.tensor([list(prefix) + list(b.suffix)], dtype=torch.long)
        tgt = torch.zeros_like(ids)
        tgt[0, :-1] = ids[0, 1:]
        mask = torch.zeros(1, ids.shape[1], dtype=dtype)
        m = b.mask()
        if m:
            mask[0, L - 1: L - 1 + len(m)] = torch.tensor(m, dtype=dtype)
        logits = model(ids)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).double(),
                              tgt.reshape(-1), reduction="none").view(tgt.shape)
        loss = (nll * mask).sum() / mask.sum().clamp_min(1)
        (loss * b.weight).backward()
        loss_sum += float(loss.item()) * b.weight
        with torch.no_grad():
            logits_list.append(logits.detach())
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss_sum, grads, logits_list


def packed_gradients(model: TinyGPT, prefix: tuple[int, ...], branches: list[Branch], *,
                     dtype=torch.float64):
    model.zero_grad(set_to_none=True)
    batch = pack_shared(prefix, branches, dtype=dtype)
    loss = packed_loss(model, batch, reduction="weighted_sum")
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss.item()), grads, batch, loss


def compare_gradients(reference: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor]) -> dict:
    max_abs, max_rel, worst = 0.0, 0.0, None
    total_sq = 0.0
    for name, g in reference.items():
        h = candidate[name]
        d = (g - h).abs()
        rel = (d / g.abs().clamp_min(1e-12)).max().item()
        if d.max().item() > max_abs:
            max_abs, worst = d.max().item(), name
        max_rel = max(max_rel, rel)
        total_sq += float(g.norm() ** 2)
    return {"max_abs": max_abs, "max_rel": max_rel, "worst": worst,
            "ref_norm_total": total_sq ** 0.5}


def gradient_equivalence(seed: int = 0, *, branches: int = 4, prefix_len: int = 12,
                         suffix_lens: Optional[list[int]] = None, vocab: int = 64,
                         masked_observations: bool = False, dtype=torch.float64) -> dict:
    torch.manual_seed(seed)
    cfg = TinyConfig(vocab=vocab, dim=48, layers=3, heads=4, max_len=256)
    model = TinyGPT(cfg).to(dtype)
    clone = copy.deepcopy(model)
    g = torch.Generator().manual_seed(seed + 1)
    prefix = tuple(torch.randint(0, vocab, (prefix_len,), generator=g).tolist())
    lens = suffix_lens or [5 + (i % 4) for i in range(branches)]
    bs = []
    for i, L in enumerate(lens):
        suf = tuple(torch.randint(0, vocab, (L,), generator=g).tolist())
        mask = [1] * L
        if masked_observations:
            # every third token is an environment observation, not trained
            mask = [0 if (j % 3 == 2 and j != 0) else 1 for j in range(L)]
        bs.append(Branch(suf, tuple(mask), weight=1.0 + 0.3 * i))
    ref_loss, ref_grads, ref_logits = independent_gradients(model, prefix, bs, dtype=dtype)
    pack_loss, pack_grads, batch, _ = packed_gradients(clone, prefix, bs, dtype=dtype)
    cmp = compare_gradients(ref_grads, pack_grads)
    logit_diffs = []
    packed_logits = clone(batch.input_ids, attn_bias=batch.attn_bias, positions=batch.positions)
    for (s, e), lg in zip(batch.slices, ref_logits):
        packed_lg = packed_logits[0, s:e]
        ref_lg = lg[0, prefix_len:]
        logit_diffs.append(float((packed_lg - ref_lg).abs().max().detach()))
    boundary_diff = float((packed_logits[0, prefix_len - 1] - ref_logits[0][0, prefix_len - 1]).abs().max().detach())
    return {
        "branches": branches,
        "prefix_len": prefix_len,
        "suffix_lens": lens,
        "masked_observations": masked_observations,
        "reference_loss": ref_loss,
        "packed_loss": pack_loss,
        "loss_diff": abs(ref_loss - pack_loss),
        "grad_max_abs": cmp["max_abs"],
        "grad_max_rel": cmp["max_rel"],
        "worst_param": cmp["worst"],
        "logit_max_abs": max(logit_diffs),
        "boundary_logit_max_abs": boundary_diff,
        "tokens_independent": sum(len(prefix) + len(b.suffix) for b in bs),
        "tokens_packed": len(prefix) + sum(len(b.suffix) for b in bs),
        "prefix_reuse_fraction": 1 - (len(prefix) + sum(len(b.suffix) for b in bs)) /
                                sum(len(prefix) + len(b.suffix) for b in bs),
    }
