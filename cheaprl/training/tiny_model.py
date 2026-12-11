"""A tiny decoder-only transformer used as the training oracle.

It exists so gradient equivalence can be tested in float64 with no framework
magic: every mask, position, and normalization is explicit and inspectable.
This model is *not* the local agent model; it is the mathematical test rig.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TinyConfig:
    vocab: int = 64
    dim: int = 48
    layers: int = 3
    heads: int = 4
    max_len: int = 256
    dropout: float = 0.0


class Block(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.dim)
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim)
        self.proj = nn.Linear(cfg.dim, cfg.dim)
        self.ln2 = nn.LayerNorm(cfg.dim)
        self.fc1 = nn.Linear(cfg.dim, 4 * cfg.dim)
        self.fc2 = nn.Linear(4 * cfg.dim, cfg.dim)
        self.heads = cfg.heads
        self.head_dim = cfg.dim // cfg.heads
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, attn_bias: Optional[torch.Tensor]) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        shape = (b, t, self.heads, self.head_dim)
        q, k, v = (z.view(shape).transpose(1, 2) for z in (q, k, v))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_bias is None:
            causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
            scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)
        else:
            scores = scores + attn_bias
        att = self.drop(F.softmax(scores, dim=-1))
        out = (att @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.proj(out)
        x = x + self.fc2(self.drop(F.gelu(self.fc1(self.ln2(x)))))
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg: TinyConfig = TinyConfig()):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab, cfg.dim)
        self.pos = nn.Embedding(cfg.max_len, cfg.dim)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.ln_f = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, *, attn_bias: Optional[torch.Tensor] = None,
                positions: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t = input_ids.shape
        if positions is None:
            positions = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, -1)
        x = self.tok(input_ids) + self.pos(positions)
        for blk in self.blocks:
            x = blk(x, attn_bias)
        return self.head(self.ln_f(x))


def causal_bias(t: int, dtype=torch.float64) -> torch.Tensor:
    m = torch.zeros(t, t, dtype=dtype)
    m.masked_fill_(torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1), torch.finfo(dtype).min)
    return m


def sequence_loss(model: TinyGPT, input_ids: torch.Tensor, target_ids: torch.Tensor,
                  loss_mask: torch.Tensor, *, positions: Optional[torch.Tensor] = None,
                  attn_bias: Optional[torch.Tensor] = None, reduction: str = "mean") -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy on positions where `loss_mask` is 1.

    `input_ids` and `target_ids` have the same shape; target at position i is the
    next token. Returns (loss, per_position_nll).
    """
    logits = model(input_ids, attn_bias=attn_bias, positions=positions)
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).double(),
                          target_ids.reshape(-1), reduction="none").view(target_ids.shape)
    masked = nll * loss_mask.to(nll.dtype)
    if reduction == "mean":
        denom = loss_mask.sum().clamp_min(1)
        return masked.sum() / denom, nll
    if reduction == "sum":
        return masked.sum(), nll
    if reduction == "none":
        return masked, nll
    raise ValueError(reduction)
