"""GRPO for HuggingFace causal LMs: the one canonical objective, two execution paths.

Objective (per token t of response i in group g, mask m, behaviour log-probs from the rollout):

    r    = exp(logp_theta(t) - logp_behavior(t))        (both under the sampling temperature)
    J    = sum_g sum_i sum_t m * min(r A_i, clip(r, 1-eps_lo, 1+eps_hi) A_i) / N_tok
    loss = -J  (+ beta * k3-KL to the frozen base policy, optional)

Execution paths, which must give the same loss and gradients (tests/test_grpo_exact.py, scripts/phase5/math_p5.py):
  * `independent_grpo_loss`: one forward per (prompt + response) -- the reference;
  * `packed_grpo_loss`     : the group's prompt is processed ONCE; responses are packed after it with a
                             block-causal mask (no response sees a sibling) and positions restarting at len(prompt).

Memory (Phase 5): only positions that predict response tokens reach the LM head, and the LM head + log-softmax
run in row chunks under checkpointing, so full-vocabulary logits for all scored tokens never exist at once. The
normalisation is exact (full-vocabulary logsumexp per row); only the peak memory changes. Chunking turns on
automatically when the logits would exceed `LOGIT_CHUNK_BYTES`.

Removed in Phase 5: the CPU tree-attention path (slower and larger than dense on every measured CPU workload; the
dense mask is O(T^2) but stays far below activation memory, which is O(T) * ~1.7 MB/token for Qwen2.5-0.5B).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch.utils.checkpoint import checkpoint

LOGIT_CHUNK_BYTES = 64 * 2**20  # fp32 logits per chunk; 64 MiB measured -19% peak vs 256 MiB -3% at (8,256,64), no slowdown


@dataclass
class GroupData:
    prefix: tuple[int, ...]
    responses: list[tuple[int, ...]]
    masks: list[tuple[int, ...]]
    old_logprobs: list[torch.Tensor]
    advantages: list[float]
    ref_logprobs: Optional[list[torch.Tensor]] = None  # base policy, for the optional KL term
    policy_version: Optional[int] = None               # version that generated the responses

    def ntok(self) -> int:
        return int(sum(sum(m) for m in self.masks))


def group_advantages(rewards: list[float], *, scale_by_std: bool = True, sample_std: bool = False,
                     eps: float = 1e-4) -> Optional[list[float]]:
    """Group-relative advantages. None for a zero-variance group (no policy-gradient signal).

    `sample_std=False` divides by the population std (cheapRL default); `True` uses the Bessel-corrected sample std
    (TRL / veRL). The two differ by the constant factor sqrt((n-1)/n) per group size, i.e. a learning-rate rescale."""
    n = len(rewards)
    if n < 2:
        return None
    mu = sum(rewards) / n
    ss = sum((r - mu) ** 2 for r in rewards)
    if ss / n < 1e-12:
        return None
    sd = (ss / (n - 1 if sample_std else n)) ** 0.5
    return [(r - mu) / (sd + eps) if scale_by_std else (r - mu) for r in rewards]


def _lp_rows(lm_head, hidden: torch.Tensor, targets: torch.Tensor, temperature: float) -> torch.Tensor:
    logits = lm_head(hidden)
    if logits.dtype != torch.float64:
        logits = logits.float()
    logits = logits / temperature
    return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)


def token_logprobs(lm_head, hidden: torch.Tensor, targets: torch.Tensor, temperature: float, *,
                   chunk_bytes: Optional[int] = LOGIT_CHUNK_BYTES) -> torch.Tensor:
    """log p(target | hidden) for each row; exact full-vocabulary normalisation. Rows are processed in chunks whose
    logits are recomputed in backward (checkpoint), so peak logit memory is one chunk instead of all rows."""
    n, vocab = hidden.shape[0], lm_head.weight.shape[0]
    rows = max(1, chunk_bytes // (vocab * 4)) if chunk_bytes else n
    if n <= rows:
        return _lp_rows(lm_head, hidden, targets, temperature)
    if not torch.is_grad_enabled():
        return torch.cat([_lp_rows(lm_head, hidden[i:i + rows], targets[i:i + rows], temperature)
                          for i in range(0, n, rows)])
    return torch.cat([checkpoint(_lp_rows, lm_head, hidden[i:i + rows], targets[i:i + rows], temperature,
                                 use_reentrant=False) for i in range(0, n, rows)])


def objective(new_lps: list[torch.Tensor], gd: GroupData, clip: float, clip_high: Optional[float],
              ntok_norm: float, kl_beta: float) -> tuple[torch.Tensor, dict]:
    hi = clip if clip_high is None else clip_high
    total = new_lps[0].new_zeros(())
    clipped, ntok, kl_sum, ratios = 0, 0, 0.0, []
    for i, (lp, old, adv, m) in enumerate(zip(new_lps, gd.old_logprobs, gd.advantages, gd.masks)):
        mask = torch.tensor(m, dtype=lp.dtype, device=lp.device)
        ratio = torch.exp(lp - old.to(lp.device, lp.dtype))
        sur = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + hi) * adv)
        total = total - (sur * mask).sum() / ntok_norm
        if kl_beta and gd.ref_logprobs is not None:
            d = gd.ref_logprobs[i].to(lp.device, lp.dtype) - lp
            k3 = torch.exp(d) - d - 1
            total = total + kl_beta * (k3 * mask).sum() / ntok_norm
            kl_sum += float((k3.detach() * mask).sum())
        with torch.no_grad():
            r = ratio.detach()
            clipped += int((((r < 1 - clip) | (r > 1 + hi)).to(mask.dtype) * mask).sum())
            ntok += int(mask.sum())
            ratios.append(r[mask > 0])
    allr = torch.cat(ratios) if ratios else torch.ones(1)
    return total, {"clipped": clipped, "tokens": ntok, "kl_sum": kl_sum,
                   "ratio_max": float(allr.max()), "ratio_min": float(allr.min()),
                   "ratio_mean": float(allr.mean())}


def independent_grpo_loss(model, groups: list[GroupData], *, clip: float = 0.2, clip_high: Optional[float] = None,
                          temperature: float = 1.0, ntok_norm: Optional[float] = None, kl_beta: float = 0.0,
                          backward: bool = False, chunk_bytes: Optional[int] = LOGIT_CHUNK_BYTES):
    """Reference path: every response is its own forward pass over prompt + response."""
    ntok_norm = ntok_norm or sum(g.ntok() for g in groups)
    total, stats = None, {"clipped": 0, "tokens": 0, "kl_sum": 0.0}
    for gd in groups:
        lps = []
        P = len(gd.prefix)
        for resp in gd.responses:
            ids = torch.tensor([list(gd.prefix) + list(resp)], device=model.device)
            h = model.model(input_ids=ids).last_hidden_state[0, P - 1:P - 1 + len(resp)]
            lps.append(token_logprobs(model.lm_head, h, torch.tensor(resp, device=model.device), temperature, chunk_bytes=chunk_bytes))
        loss, st = objective(lps, gd, clip, clip_high, ntok_norm, kl_beta)
        if backward:
            loss.backward()
            loss = loss.detach()
        total = loss if total is None else total + loss
        for k in stats:
            stats[k] += st[k]
    return total, stats


@dataclass
class PackedBatch:
    input_ids: torch.Tensor        # (1, T): prefix ++ response_1 ++ ... ++ response_N
    attn_bias: torch.Tensor        # (1, 1, T, T) additive mask: block-causal, no sibling attention
    positions: torch.Tensor        # (1, T): positions restart at len(prefix) for every response
    slices: list[tuple[int, int]]  # response spans in the packed sequence
    prefix_len: int


def pack_shared(prefix, responses, *, dtype=torch.float32) -> PackedBatch:
    prefix = tuple(prefix)
    if not prefix or not responses or any(len(r) == 0 for r in responses):
        raise ValueError("pack_shared needs a non-empty prefix and non-empty responses")
    p = len(prefix)
    seq, slices = list(prefix), []
    for r in responses:
        slices.append((len(seq), len(seq) + len(r)))
        seq.extend(r)
    T = len(seq)
    pos = torch.empty(1, T, dtype=torch.long)
    pos[0, :p] = torch.arange(p)
    allowed = torch.zeros(T, T, dtype=torch.bool)
    allowed[:p, :p] = torch.ones(p, p, dtype=torch.bool).tril()
    for s, e in slices:
        pos[0, s:e] = torch.arange(p, p + e - s)
        allowed[s:e, :p] = True
        allowed[s:e, s:e] = torch.ones(e - s, e - s, dtype=torch.bool).tril()
    bias = torch.zeros(1, 1, T, T, dtype=dtype).masked_fill_(~allowed, torch.finfo(dtype).min)
    return PackedBatch(torch.tensor([seq]), bias, pos, slices, p)


def packed_logprobs(model, batch: PackedBatch, *, temperature: float,
                    chunk_bytes: Optional[int] = LOGIT_CHUNK_BYTES) -> list[torch.Tensor]:
    dev = model.device
    hidden = model.model(input_ids=batch.input_ids.to(dev), attention_mask=batch.attn_bias.to(dev),
                         position_ids=batch.positions.to(dev)).last_hidden_state[0]
    p, ids = batch.prefix_len, batch.input_ids[0].to(dev)
    # response token 0 is predicted by the shared last prompt position; token k>0 by its own branch position
    pos, spans = [], []
    for s, e in batch.slices:
        spans.append((len(pos), len(pos) + e - s))
        pos.append(p - 1)
        pos.extend(range(s, e - 1))
    tgt = torch.cat([ids[s:e] for s, e in batch.slices])
    lp = token_logprobs(model.lm_head, hidden[torch.tensor(pos, device=dev)], tgt, temperature, chunk_bytes=chunk_bytes)
    return [lp[a:b] for a, b in spans]


def packed_grpo_loss(model, gd: GroupData, *, clip: float = 0.2, clip_high: Optional[float] = None,
                     temperature: float = 1.0, ntok_norm: Optional[float] = None, kl_beta: float = 0.0,
                     chunk_bytes: Optional[int] = LOGIT_CHUNK_BYTES):
    """Shared-prefix path: the prompt is processed once for the whole group."""
    batch = pack_shared(gd.prefix, gd.responses, dtype=next(model.parameters()).dtype)
    lps = packed_logprobs(model, batch, temperature=temperature, chunk_bytes=chunk_bytes)
    return objective(lps, gd, clip, clip_high, ntok_norm or gd.ntok(), kl_beta)
