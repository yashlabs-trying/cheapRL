"""Prefix-affinity scheduling.

Two things are provided:

  * a discrete-event simulator for exploring admission/eviction policies with
    shared prefixes (clearly labelled synthetic);
  * a real batched-decode measurement that batches branches sharing a prefix on
    the local model and compares logits and wall time with per-branch decoding.

The simulator is not evidence about model speed; the batched measurement is.
"""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from .kv import KVCache, PrefixCache, cache_blocks, make_dynamic_cache, unique_cache_bytes
from .model import LocalModel


@dataclass(frozen=True)
class Request:
    id: str
    tokens: tuple[int, ...]
    arrival: float = 0.0
    decode_tokens: int = 8


@dataclass
class SimResult:
    policy: str
    makespan: float
    cache_hit_tokens: int
    cache_miss_tokens: int
    p50_wait: float
    p95_wait: float
    evictions: int

    def as_dict(self) -> dict:
        return self.__dict__


def _shared_prefix_len(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class PrefixTrie:
    """Counts how many requests share each token prefix (synthetic scheduler)."""

    def __init__(self):
        self.children: dict[int, "PrefixTrie"] = {}
        self.count = 0

    def insert(self, tokens: tuple[int, ...]) -> None:
        node = self
        node.count += 1
        for t in tokens:
            node = node.children.setdefault(t, PrefixTrie())
            node.count += 1


def simulate(requests: list[Request], *, policy: str = "affinity", cache_capacity: int = 4096,
             prefills_per_s: float = 2000.0, decodes_per_s: float = 200.0,
             batch: int = 8) -> SimResult:
    """Discrete-event simulation. Synthetic: costs are normalized rates."""
    if policy not in ("fcfs", "affinity"):
        raise ValueError(policy)
    cache: dict[str, tuple[int, ...]] = {}
    cache_tokens = 0
    now = 0.0
    waits: list[float] = []
    hit = miss = evictions = 0
    pending = sorted(requests, key=lambda r: (r.arrival, r.id))
    while pending:
        now = max(now, pending[0].arrival)
        batch_reqs = pending[:batch]
        pending = pending[batch:]
        if policy == "affinity":
            # put requests with the longest shared prefix first in the batch
            batch_reqs.sort(key=lambda r: -max((_shared_prefix_len(r.tokens, c) for c in cache.values()), default=0))
        else:
            batch_reqs.sort(key=lambda r: (r.arrival, r.id))
        for r in batch_reqs:
            waits.append(max(0.0, now - r.arrival))
            best = max(cache.values(), key=lambda c: _shared_prefix_len(r.tokens, c), default=())
            shared = _shared_prefix_len(r.tokens, best) if best else 0
            hit += shared
            new = len(r.tokens) - shared
            miss += new
            cache[r.id] = r.tokens
            cache_tokens += new
            while cache_tokens > cache_capacity and cache:
                victim = max(cache, key=lambda k: cache[k])
                if victim == r.id and len(cache) == 1:
                    break
                cache_tokens -= len(cache.pop(victim))
                evictions += 1
            now += new / prefills_per_s + r.decode_tokens / decodes_per_s
    waits.sort()
    p = lambda q: waits[min(len(waits) - 1, int(q * len(waits)))] if waits else 0.0
    return SimResult(policy, now, hit, miss, p(0.5), p(0.95), evictions)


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
