"""HISTORICAL BASELINE ONLY (not part of cheapRL): Phase 4 segmented KV (cheaprl/inference/segkv.py) and
kv.cache_blocks, copied verbatim from commit 165c9b9 so the Phase 5 rollout benchmark can re-run the Phase 4 path."""
"""Persistent shared-prefix KV for branch decoding (exact, no prefix copies).

HF `DynamicCache` appends with `torch.cat`, so after the first generated token
every branch owns a private copy of the shared prefix (N x P storage). This
module keeps the prefix physically once and gives each branch a preallocated
private suffix buffer:

    prefix K/V   : (1, Hkv, P, D)          shared, immutable, never copied
    suffix K/V   : (N, Hkv, S_max, D)      branch-private, written in place

Attention is computed per segment and merged exactly with log-sum-exp
(Hydragen-style). The prefix segment is evaluated for all N branches as one
matrix product by folding branches into the query dimension, so the prefix is
read once per step instead of N times. No (N, P) tensor is ever materialized.

Exactness: softmax over [prefix ++ suffix] equals
    (e^{m_p-m} U_p + e^{m_s-m} U_s) / (e^{m_p-m} l_p + e^{m_s-m} l_s)
where U = sum_j e^{s_j - m_seg} v_j, l = sum_j e^{s_j - m_seg}, m = max(m_p, m_s).

Integration: a custom attention function is registered with transformers'
`AttentionInterface`; `SegmentedCache.update` returns lightweight segment
handles instead of concatenated tensors. Masks are passed as a prepared dict
so HF does not build an (N, P+S) mask. Only decode/extension of branches is
handled here; prefill uses the normal model path.
"""


from dataclasses import dataclass
from typing import Optional

import torch

ATTN_NAME = "cheaprl_segmented"


@dataclass
class SegKV:
    prefix: torch.Tensor   # (1, Hkv, P, D)
    suffix: torch.Tensor   # (N, Hkv, S_cur, D) view of the private buffer
    suffix_len: torch.Tensor  # (N,) valid suffix tokens per branch (incl. new)
    q_len: int


def segmented_attention(q: torch.Tensor, kv_k: SegKV, kv_v: SegKV, scale: float) -> torch.Tensor:
    """q: (N, H, T, D). Returns (N, T, H, D) exact attention over prefix ++ suffix.

    New queries occupy the last `q_len` valid suffix slots of each branch and are
    causal among themselves; positions past `suffix_len` are masked.
    """
    N, H, T, D = q.shape
    Kp, Vp = kv_k.prefix, kv_v.prefix
    Hkv = Kp.shape[1]
    g = H // Hkv
    P = Kp.shape[2]
    # ---- prefix segment: one GEMM over all branches' queries
    qf = q.reshape(N, Hkv, g, T, D).permute(1, 0, 2, 3, 4).reshape(1, Hkv, N * g * T, D)
    if P > 0:
        sp = torch.matmul(qf, Kp.transpose(-1, -2)) * scale            # (1,Hkv,M,P)
        mp = sp.amax(-1, keepdim=True)
        ep = torch.exp(sp - mp)
        lp = ep.sum(-1, keepdim=True)
        up = torch.matmul(ep, Vp)                                         # (1,Hkv,M,D)
        unfold = lambda x: x.reshape(Hkv, N, g, T, x.shape[-1]).permute(1, 0, 2, 3, 4).reshape(N, H, T, x.shape[-1])
        mp, lp, up = unfold(mp), unfold(lp), unfold(up)
    # ---- suffix segment: per branch
    Ks, Vs = kv_k.suffix, kv_v.suffix
    S = Ks.shape[2]
    if S > 0:
        qs = q.reshape(N, Hkv, g * T, D)
        ss = (torch.matmul(qs, Ks.transpose(-1, -2)) * scale).reshape(N, H, T, S)
        # query t of branch b sits at suffix slot L_b - T + t; it may see slots <= that
        L = kv_k.suffix_len.view(N, 1, 1, 1)
        qpos = (L - T + torch.arange(T).view(1, 1, T, 1))
        kpos = torch.arange(S).view(1, 1, 1, S)
        ss = ss.masked_fill(kpos > qpos, float("-inf"))
        ms = ss.amax(-1, keepdim=True)
        ms_safe = torch.where(torch.isfinite(ms), ms, torch.zeros_like(ms))
        es = torch.exp(ss - ms_safe)
        ls = es.sum(-1, keepdim=True)
        us = torch.matmul(es.reshape(N, Hkv, g * T, S), Vs).reshape(N, H, T, D)
    if P > 0 and S > 0:
        m = torch.maximum(mp, ms)
        a, b = torch.exp(mp - m), torch.exp(ms - m)
        b = torch.where(torch.isfinite(ms), b, torch.zeros_like(b))
        out = (a * up + b * us) / (a * lp + b * ls)
    elif P > 0:
        out = up / lp
    else:
        out = us / ls
    return out.transpose(1, 2)  # (N, T, H, D)


def _attn_fn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    if not isinstance(key, SegKV):
        raise TypeError("cheaprl_segmented attention requires a SegmentedCache")
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    return segmented_attention(query, key, value, scale), None


def register() -> None:
    from transformers import AttentionInterface
    AttentionInterface.register(ATTN_NAME, _attn_fn)


class SegmentedCache:
    """Shared prefix (stored once) + private per-branch suffix buffers."""

    is_compileable = False

    def __init__(self, prefix_blocks: list[tuple[torch.Tensor, torch.Tensor]], branches: int, max_new: int):
        self.prefix = [(k.contiguous(), v.contiguous()) for k, v in prefix_blocks]
        for k, _ in self.prefix:
            if k.shape[0] != 1:
                raise ValueError("prefix must have batch 1")
        self.N = branches
        self.P = int(self.prefix[0][0].shape[2]) if self.prefix else 0
        _, hkv, _, d = self.prefix[0][0].shape
        dt = self.prefix[0][0].dtype
        self.max_new = max_new
        self.sk = [torch.zeros(branches, hkv, max_new, d, dtype=dt) for _ in self.prefix]
        self.sv = [torch.zeros(branches, hkv, max_new, d, dtype=dt) for _ in self.prefix]
        self.lengths = torch.zeros(branches, dtype=torch.long)
        self._pending: Optional[int] = None

    # HF calls update(key, value, layer_idx) once per layer per forward
    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        T = key_states.shape[2]
        start = int(self.lengths.max()) if layer_idx == 0 else self._start
        if layer_idx == 0:
            if not bool((self.lengths == self.lengths[0]).all()):
                raise ValueError("branches must advance in lockstep (equal suffix lengths)")
            if start + T > self.max_new:
                raise ValueError("suffix buffer full")
            self._start = start
        self.sk[layer_idx][:, :, start:start + T] = key_states
        self.sv[layer_idx][:, :, start:start + T] = value_states
        new_len = torch.full((self.N,), start + T, dtype=torch.long)
        if layer_idx == len(self.prefix) - 1:
            self.lengths = new_len
        kp, vp = self.prefix[layer_idx]
        k = SegKV(kp, self.sk[layer_idx][:, :, :start + T], new_len, T)
        v = SegKV(vp, self.sv[layer_idx][:, :, :start + T], new_len, T)
        return k, v

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.P + int(self.lengths.max())

    def physical_bytes(self) -> dict:
        pre = sum(t.numel() * t.element_size() for kv in self.prefix for t in kv)
        used = int(self.lengths.max())
        suf_used = sum(t[:, :, :used].numel() * t.element_size() for t in self.sk + self.sv)
        suf_alloc = sum(t.numel() * t.element_size() for t in self.sk + self.sv)
        return {"prefix_bytes": pre, "suffix_used_bytes": suf_used, "suffix_allocated_bytes": suf_alloc,
                "total_allocated_bytes": pre + suf_alloc, "total_used_bytes": pre + suf_used}


@torch.no_grad()
def decode_branches(model, prefix_blocks, first_tokens: list[int], steps: int, *,
                    greedy: bool = True, return_logits: bool = False):
    """Greedy-decode N branches from one shared prefix with a SegmentedCache.

    `model` is an HF CausalLM whose attention implementation is ATTN_NAME.
    Returns (tokens per branch, list of per-step logits if requested, cache).
    """
    N = len(first_tokens)
    cache = SegmentedCache(prefix_blocks, N, steps + 1)
    P = cache.P
    cur = torch.tensor(first_tokens, dtype=torch.long).view(N, 1)
    out = [[t] for t in first_tokens]
    logits_hist = []
    for step in range(steps):
        pos = torch.full((N, 1), P + step, dtype=torch.long)
        o = model(input_ids=cur, position_ids=pos, past_key_values=cache,
                  attention_mask={"full_attention": None}, use_cache=True)
        lg = o.logits[:, -1].float()
        if return_logits:
            logits_hist.append(lg)
        nxt = torch.argmax(lg, -1)
        for i in range(N):
            out[i].append(int(nxt[i]))
        cur = nxt.view(N, 1)
    return out, logits_hist, cache


def cache_blocks(cache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if cache is None:
        return []
    out = []
    for layer in cache.layers:
        if getattr(layer, "keys", None) is None:
            continue
        out.append((layer.keys, layer.values))
    return out


