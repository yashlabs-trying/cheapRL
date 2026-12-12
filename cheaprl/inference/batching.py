"""Batched decode of branches that share a prefix (real model).

The prefix-affinity simulator that used to live here was removed in the repair
milestone: it never changed execution order relative to FCFS, it was not used by
any execution path, and on the real model plain prefix grouping (which group
rollouts already do) beat bounded affinity reordering. See
reports/repair/SCHEDULER_QUALIFICATION.md. The frozen code is kept in
scripts/repair/legacy_affinity_sim.py.
"""

from __future__ import annotations

import time

import torch

from .kv import KVCache, PrefixCache, cache_blocks, make_dynamic_cache, unique_cache_bytes
from .model import LocalModel


def batched_extend(model: LocalModel, caches: list[KVCache], tokens: list[int]):
    """Extend B branches that share a prefix in one forward pass.

    Requires all caches to have the same length (the shared prefix). Returns
    logits of shape (B, V) for the next token and the time taken.
    """
    if not caches:
        raise ValueError("no caches")
    lengths = {c.length for c in caches}
    if len(lengths) != 1:
        raise ValueError("all caches must share the same prefix length")
    layers = len(caches[0].blocks)
    blocks = []
    for i in range(layers):
        k = torch.cat([c.blocks[i][0] for c in caches], dim=0)
        v = torch.cat([c.blocks[i][1] for c in caches], dim=0)
        blocks.append((k, v))
    dc = make_dynamic_cache(blocks)
    ids = torch.tensor(tokens, dtype=torch.long).view(len(caches), 1)
    t0 = time.perf_counter()
    logits, past, dt = model.extend(dc, ids)
    elapsed = time.perf_counter() - t0
    return logits[:, -1, :].float(), elapsed


def batched_vs_individual(model: LocalModel, base_tokens: tuple[int, ...], next_tokens: list[int]) -> dict:
    mgr = PrefixCache(model)
    base, _ = mgr.prefill(tuple(base_tokens), store=True)
    branches = [base.fork() for _ in next_tokens]
    t0 = time.perf_counter()
    single = []
    for b, tok in zip(branches, next_tokens):
        _kv, lg = mgr.extend(b, [tok])
        single.append(lg[0, -1].float())
    single_s = time.perf_counter() - t0
    batched_logits, batched_s = batched_extend(model, branches, next_tokens)
    diffs = [float((single[i] - batched_logits[i]).abs().max()) for i in range(len(next_tokens))]
    return {
        "branches": len(next_tokens),
        "single_seconds": round(single_s, 6),
        "batched_seconds": round(batched_s, 6),
        "speedup": round(single_s / batched_s, 3) if batched_s else None,
        "max_logit_diff": max(diffs),
        "prefix_bytes": unique_cache_bytes(base.blocks),
        "batched_prefix_bytes": base.byte_size() * len(next_tokens),
    }
