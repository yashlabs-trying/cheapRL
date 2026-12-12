"""Frozen prefix-affinity simulator (removed from production; kept as evidence).

Copied verbatim from cheaprl/inference/scheduler.py at 90fd51a so
scheduler_qual.py stays reproducible. Known defect: evictions subtract full
request lengths while admissions add only unshared tokens.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Optional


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


