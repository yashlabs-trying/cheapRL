"""Minimal LoRA injection (no external dependency).

The base weights are frozen; only the low-rank A/B factors are trainable. This
is enough to qualify a real LoRA GRPO update locally without downloading PEFT.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: int = 8):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank, self.alpha = rank, alpha
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)
        self.enabled = True

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            out = out + (x @ self.A.t() @ self.B.t()) * self.scale
        return out

    def set_enabled(self, flag: bool) -> None:
        self.enabled = flag


def inject_lora(model, *, targets=("q_proj", "v_proj"), rank: int = 4, alpha: int = 8) -> list[LoRALinear]:
    layers = []
    for module in model.modules():
        for name in list(module._modules):
            child = module._modules[name]
            if name in targets and isinstance(child, nn.Linear):
                lora = LoRALinear(child, rank=rank, alpha=alpha)
                module._modules[name] = lora
                layers.append(lora)
    for p in model.parameters():
        p.requires_grad_(False)
    for lora in layers:
        lora.A.requires_grad_(True)
        lora.B.requires_grad_(True)
    return layers


def lora_parameters(layers: list[LoRALinear]) -> list[nn.Parameter]:
    out = []
    for l in layers:
        out += [l.A, l.B]
    return out


def set_lora_enabled(layers: list[LoRALinear], flag: bool) -> None:
    for l in layers:
        l.set_enabled(flag)


def lora_state(layers: list[LoRALinear]) -> dict[str, torch.Tensor]:
    state = {}
    for i, l in enumerate(layers):
        state[f"{i}.A"] = l.A.detach().clone()
        state[f"{i}.B"] = l.B.detach().clone()
    return state
