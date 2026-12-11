"""GRPO reference implementation and the logged-logprob optimization.

The objective follows the upstream `train_grpo.py`:
  advantage = (r - mean(group)) / (std(group) + eps), zero-variance groups skipped;
  ratio     = exp(logp_new - logp_old);
  loss      = -sum(min(ratio * A, clamp(ratio, 1-c, 1+c) * A)) / n_tokens,
  with no KL term and AdamW on LoRA parameters upstream.

Two paths are provided:
  * `reference_group_loss` recomputes old logprobs with a forward pass (upstream);
  * `group_loss_from_logged` uses logprobs captured during generation.

`verify_logged_logprobs` checks that logged probabilities match a recomputation
within tolerance. If they do not, the caller must keep recomputation enabled.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

from .tiny_model import TinyGPT
from .tree_pack import Branch, pack_shared, packed_grpo_loss


@dataclass
class Sample:
    response: tuple[int, ...]
    reward: float
    loss_mask: Optional[tuple[int, ...]] = None
    logged_logprobs: Optional[torch.Tensor] = None
    policy_version: int = 0
    model_revision: str = ""


@dataclass
class Group:
    prefix: tuple[int, ...]
    samples: list[Sample]

    @property
    def rewards(self) -> list[float]:
        return [s.reward for s in self.samples]


def advantages(group: Group, *, eps: float = 1e-4) -> Optional[list[float]]:
    rs = group.rewards
    if len(rs) < 2:
        return None
    sd = statistics.pstdev(rs)
    if sd < 1e-6:
        return None
    mu = statistics.mean(rs)
    return [(r - mu) / (sd + eps) for r in rs]


def validate_group(group: Group, expected_policy_version: int) -> None:
    """Reject mixed-policy groups. A GRPO update must use one policy version."""
    versions = {s.policy_version for s in group.samples}
    if versions != {expected_policy_version}:
        raise ValueError(
            f"policy version mismatch: trainer={expected_policy_version}, samples={sorted(versions)}; "
            "stale trajectories must not enter an incompatible update"
        )


def response_logprobs(model: TinyGPT, prefix: Sequence[int], response: Sequence[int]) -> torch.Tensor:
    """Log probs of every response token, computed independently (no cache)."""
    ids = torch.tensor([list(prefix) + list(response)], dtype=torch.long)
    with torch.no_grad():
        logits = model(ids)
    p = len(prefix)
    logp = torch.log_softmax(logits[0].double(), -1)
    boundary = logp[p - 1, response[0]]
    body = logp[p:p + len(response) - 1, :].gather(
        -1, torch.tensor(list(response[1:]), dtype=torch.long).unsqueeze(-1)).squeeze(-1)
    return torch.cat([boundary.reshape(1), body])


def reference_group_loss(model: TinyGPT, group: Group, *, clip: float = 0.2,
                         old_logprobs: Optional[list[torch.Tensor]] = None,
                         ntok_norm: Optional[int] = None) -> tuple[torch.Tensor, dict]:
    adv = advantages(group)
    if adv is None:
        return torch.zeros((), dtype=torch.float64), {"skipped": True}
    total = torch.zeros((), dtype=torch.float64)
    ntok = ntok_norm or sum(sum(s.loss_mask or (1,) * len(s.response)) for s in group.samples)
    stats = {"mean_ratio": 0.0, "clipped": 0, "samples": len(group.samples), "skipped": False}
    ratios_all = []
    for i, (s, a) in enumerate(zip(group.samples, adv)):
        ids = torch.tensor([list(group.prefix) + list(s.response)], dtype=torch.long)
        logits = model(ids)
        p = len(group.prefix)
        logp = torch.log_softmax(logits[0].double(), -1)
        boundary = logp[p - 1, s.response[0]]
        body = logp[p:p + len(s.response) - 1, :].gather(
            -1, torch.tensor(list(s.response[1:]), dtype=torch.long).unsqueeze(-1)).squeeze(-1)
        new_lp = torch.cat([boundary.reshape(1), body])
        old = old_logprobs[i] if old_logprobs is not None else s.logged_logprobs
        if old is None:
            raise ValueError("old logprobs required")
        ratio = torch.exp(new_lp - old)
        sur = torch.minimum(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a)
        mask = torch.tensor(list(s.loss_mask or (1,) * len(s.response)), dtype=torch.float64)
        total = total + (-(sur * mask).sum() / ntok)
        ratios_all.append(ratio.detach())
        stats["clipped"] += int((((ratio - 1).abs() > clip) * mask).sum())
    stats["mean_ratio"] = float(torch.cat(ratios_all).mean()) if ratios_all else 0.0
    return total, stats


def packed_group_loss(model: TinyGPT, group: Group, *, clip: float = 0.2,
                      old_logprobs: Optional[list[torch.Tensor]] = None,
                      ntok_norm: Optional[int] = None) -> tuple[torch.Tensor, dict]:
    adv = advantages(group)
    if adv is None:
        return torch.zeros((), dtype=torch.float64), {"skipped": True}
    branches = [Branch(tuple(s.response), s.loss_mask, 1.0) for s in group.samples]
    batch = pack_shared(group.prefix, branches)
    olds = old_logprobs if old_logprobs is not None else [s.logged_logprobs for s in group.samples]
    if any(o is None for o in olds):
        raise ValueError("old logprobs required")
    ntok = ntok_norm or int(sum(batch.branch_tokens(i) for i in range(len(branches))))
    loss, stats = packed_grpo_loss(model, batch, olds, adv, clip, ntok_norm=ntok, return_stats=True)
    stats["samples"] = len(group.samples)
    stats["skipped"] = False
    return loss, stats


def group_gradients(model: TinyGPT, group: Group, *, packed: bool, clip: float = 0.2,
                    old_logprobs: Optional[list[torch.Tensor]] = None) -> tuple[float, dict]:
    model.zero_grad(set_to_none=True)
    fn = packed_group_loss if packed else reference_group_loss
    loss, stats = fn(model, group, clip=clip, old_logprobs=old_logprobs)
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss.item()), grads


def verify_logged_logprobs(model: TinyGPT, group: Group, *, atol: float = 1e-5) -> dict:
    """Compare rollout-logged logprobs with a recomputation on the same weights."""
    diffs = []
    for s in group.samples:
        if s.logged_logprobs is None:
            continue
        recomputed = response_logprobs(model, group.prefix, s.response)
        diffs.append(float((recomputed - s.logged_logprobs).abs().max()))
    return {"checked": len(diffs), "max_abs_diff": max(diffs) if diffs else None,
            "equivalent": bool(diffs) and max(diffs) <= atol}


def make_group(seed: int = 0, *, branches: int = 4, prefix_len: int = 10,
               response_lens: Optional[list[int]] = None, vocab: int = 64,
               rewards: Optional[list[float]] = None, mask_observations: bool = False) -> Group:
    g = torch.Generator().manual_seed(seed)
    prefix = tuple(torch.randint(0, vocab, (prefix_len,), generator=g).tolist())
    lens = response_lens or [4 + i % 3 for i in range(branches)]
    samples = []
    for i, L in enumerate(lens):
        resp = tuple(torch.randint(0, vocab, (L,), generator=g).tolist())
        mask = [1] * L
        if mask_observations:
            mask = [0 if (j % 3 == 2 and j != 0) else 1 for j in range(L)]
        r = rewards[i] if rewards else float(i % 3)
        samples.append(Sample(resp, r, tuple(mask)))
    return Group(prefix, samples)
