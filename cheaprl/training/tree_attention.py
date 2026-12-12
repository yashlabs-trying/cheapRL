"""Segmented shared-prefix training attention for HF models (no dense T x T mask).

The dense packed path (`tree_pack.pack_shared`) builds a (T, T) additive mask
with T = P + N*S and the attention kernel evaluates all T^2 pairs, most of them
masked sibling pairs. This path evaluates only the pairs the tree needs:

    prefix  -> prefix   : causal, P(P+1)/2 pairs, computed once
    branch  -> prefix   : all N*S branch queries in ONE matmul against prefix K
    branch  -> own branch: causal, N * S(S+1)/2 pairs

and merges the two segments exactly with log-sum-exp (`segmented_attention`).
It is fully differentiable, so gradients through the shared prefix states are
the sum over branches, exactly as in N independent forwards.

Layout contract: branches are padded to a common length S (pad tokens carry
loss mask 0 and sit after every real token, so causality keeps them invisible
to real tokens). Packed order is [prefix | b_0 (S) | b_1 (S) | ...].
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..inference.segkv import SegKV, segmented_attention
from .tree_pack import Branch, PackedBatch, pack_shared

ATTN_NAME = "cheaprl_tree"


@dataclass(frozen=True)
class TreeLayout:
    prefix_len: int
    branches: int
    suffix_len: int


def _tree_attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, tree_layout=None, **kw):
    if tree_layout is None:
        raise ValueError("cheaprl_tree attention requires tree_layout=TreeLayout(...)")
    P, N, S = tree_layout.prefix_len, tree_layout.branches, tree_layout.suffix_len
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    H, Hkv = query.shape[1], key.shape[1]
    g = H // Hkv
    # prefix queries: ordinary causal attention over the prefix only
    qp, kp, vp = query[:, :, :P], key[:, :, :P], value[:, :, :P]
    out_p = F.scaled_dot_product_attention(qp, kp.repeat_interleave(g, 1), vp.repeat_interleave(g, 1),
                                           is_causal=True, scale=scale).transpose(1, 2)  # (1,P,H,D)
    # branch queries: [prefix | own branch] via exact segment merge
    D = query.shape[-1]
    qb = query[0, :, P:].reshape(H, N, S, D).transpose(0, 1)          # (N,H,S,D)
    ks = key[0, :, P:].reshape(Hkv, N, S, D).transpose(0, 1)          # (N,Hkv,S,D)
    vs = value[0, :, P:].reshape(Hkv, N, S, D).transpose(0, 1)
    lens = torch.full((N,), S, dtype=torch.long)
    out_b = segmented_attention(qb, SegKV(kp, ks, lens, S), SegKV(vp, vs, lens, S), scale)  # (N,S,H,D)
    out = torch.cat([out_p[0], out_b.reshape(N * S, H, D)], 0).unsqueeze(0)
    return out, None


def register() -> None:
    from transformers import AttentionInterface
    AttentionInterface.register(ATTN_NAME, _tree_attn)


def pad_branches(branches: list[Branch], pad_id: int) -> tuple[list[Branch], int]:
    S = max(len(b.suffix) for b in branches)
    out = []
    for b in branches:
        extra = S - len(b.suffix)
        out.append(Branch(tuple(b.suffix) + (pad_id,) * extra, tuple(b.mask()) + (0,) * extra, b.weight))
    return out, S


def pack_tree(prefix, branches: list[Branch], pad_id: int) -> tuple[PackedBatch, TreeLayout]:
    padded, S = pad_branches(branches, pad_id)
    batch = pack_shared(prefix, padded, dtype=torch.float32, build_mask=False)
    return batch, TreeLayout(len(tuple(prefix)), len(branches), S)


def tree_hidden(hf_model, batch: PackedBatch, layout: TreeLayout) -> torch.Tensor:
    """Final hidden states of the packed tree via segmented attention (CausalLM in)."""
    prev = hf_model.config._attn_implementation
    hf_model.set_attn_implementation(ATTN_NAME)
    try:
        out = hf_model.model(input_ids=batch.input_ids, position_ids=batch.positions,
                             attention_mask={"full_attention": None}, use_cache=False, tree_layout=layout)
    finally:
        hf_model.set_attn_implementation(prev)
    return out.last_hidden_state


def tree_logits(hf_model, batch: PackedBatch, layout: TreeLayout) -> torch.Tensor:
    return hf_model.lm_head(tree_hidden(hf_model, batch, layout))


def attention_pairs(P: int, N: int, S: int) -> dict:
    """Valid attention pairs (query, key) for each execution strategy."""
    indep = N * (P + S) * (P + S + 1) // 2
    tree = P * (P + 1) // 2 + N * (P * S + S * (S + 1) // 2)
    T = P + N * S
    return {"independent": indep, "logical_tree": tree, "dense_packed_evaluated": T * T,
            "dense_mask_bytes_fp32": T * T * 4, "packed_tokens": T, "independent_tokens": N * (P + S)}
