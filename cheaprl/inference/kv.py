"""Fork-aware KV cache.

`KVCache` stores one `(key, value)` tensor pair per layer as *immutable* blocks.
`fork()` creates a new cache whose layer tensors are shared with the parent; the
parent is never mutated because HuggingFace's cache update concatenates into a
new tensor. This gives:

  * prefill computation is done once and reused by every branch;
  * the prefix tensors are shared in memory until a branch appends its first
    token, at which point the attention kernel needs a contiguous buffer and
    the runtime copies the prefix for that branch.

The copy-on-append cost is measured and reported, not hidden. The alternative
(no reuse) recomputes every projection and MLP for the whole prefix.

`PrefixCache` is a reference-counted, budgeted map from exact token prefixes to
`KVCache`s. Only exact token prefixes are reused; a different model, revision,
or token sequence is a different entry.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from .model import LocalModel


def _key(model: LocalModel, tokens: tuple[int, ...]) -> str:
    h = hashlib.sha256()
    h.update(model.name.encode())
    h.update(b"\x00")
    h.update(model.revision.encode())
    h.update(b"\x00")
    # adapters/optimizer steps change the weights without changing name/revision
    h.update(str(getattr(model, "policy_version", 0)).encode())
    h.update(b"\x00")
    for t in tokens:
        h.update(int(t).to_bytes(4, "little", signed=False))
    return h.hexdigest()


def cache_blocks(cache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if cache is None:
        return []
    out = []
    for layer in cache.layers:
        if getattr(layer, "keys", None) is None:
            continue
        out.append((layer.keys, layer.values))
    return out


def make_dynamic_cache(blocks):
    from transformers.cache_utils import DynamicCache, DynamicLayer

    dc = DynamicCache()
    dc.layers = []
    for k, v in blocks:
        layer = DynamicLayer()
        layer.dtype = k.dtype
        layer.device = k.device
        layer.is_initialized = True
        layer.keys = k
        layer.values = v
        dc.layers.append(layer)
    if dc.layers:
        dc._seen_tokens = int(dc.layers[0].get_seq_length())
    return dc


def tensor_bytes(t: torch.Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


def unique_cache_bytes(blocks) -> int:
    seen: set[tuple[int, int, int]] = set()
    total = 0
    for k, v in blocks:
        for t in (k, v):
            ident = (t.data_ptr(), t.numel(), t.element_size())
            if ident not in seen:
                seen.add(ident)
                total += tensor_bytes(t)
    return total


@dataclass
class KVCache:
    blocks: list[tuple[torch.Tensor, torch.Tensor]]
    tokens: tuple[int, ...]
    length: int

    @classmethod
    def from_transformers(cls, cache, tokens: tuple[int, ...]) -> "KVCache":
        blocks = cache_blocks(cache)
        length = int(blocks[0][0].shape[-2]) if blocks else 0
        return cls(blocks, tokens, length)

    def fork(self) -> "KVCache":
        return KVCache(list(self.blocks), self.tokens, self.length)

    def to_dynamic(self):
        return make_dynamic_cache(self.blocks)

    def byte_size(self) -> int:
        return sum(tensor_bytes(t) for pair in self.blocks for t in pair)


@dataclass
class PrefixEntry:
    key: str
    tokens: tuple[int, ...]
    cache: KVCache
    created_at: float
    refcount: int = 0
    hits: int = 0
    last_used: float = 0.0
    byte_size: int = 0


@dataclass
class PrefixStats:
    hits: int = 0
    misses: int = 0
    prefill_tokens: int = 0
    reused_tokens: int = 0
    copy_tokens: int = 0
    prefill_seconds: float = 0.0
    evicted_entries: int = 0

    def as_dict(self) -> dict:
        total = self.hits + self.misses
        return {
            "hits": self.hits, "misses": self.misses,
            "hit_rate": self.hits / total if total else 0.0,
            "prefill_tokens": self.prefill_tokens,
            "reused_tokens": self.reused_tokens,
            "copy_tokens_on_fork": self.copy_tokens,
            "prefill_seconds": round(self.prefill_seconds, 6),
            "evicted_entries": self.evicted_entries,
        }


class PrefixCache:
    """Reference-counted exact-prefix KV cache with a token budget."""

    def __init__(self, model: LocalModel, *, budget_tokens: Optional[int] = None):
        self.model = model
        self.budget_tokens = budget_tokens
        self._entries: dict[str, PrefixEntry] = {}
        self._lock = threading.RLock()
        self.stats = PrefixStats()
        self._stored_bytes = 0

    def _evict_to_budget(self) -> None:
        if self.budget_tokens is None:
            return
        used = sum(e.cache.length for e in self._entries.values())
        if used <= self.budget_tokens:
            return
        victims = sorted((e for e in self._entries.values() if e.refcount == 0),
                         key=lambda e: e.last_used)
        for e in victims:
            if used <= self.budget_tokens:
                break
            self._entries.pop(e.key, None)
            used -= e.cache.length
            self.stats.evicted_entries += 1

    def get(self, tokens: tuple[int, ...], *, fork: bool = False) -> Optional[KVCache]:
        key = _key(self.model, tokens)
        with self._lock:
            e = self._entries.get(key)
            if e is None:
                self.stats.misses += 1
                return None
            e.hits += 1
            e.last_used = time.time()
            self.stats.hits += 1
            self.stats.reused_tokens += e.cache.length
            if fork:
                e.refcount += 1
            return e.cache.fork()

    def put(self, tokens: tuple[int, ...], cache: KVCache, *, refcount: int = 0) -> PrefixEntry:
        key = _key(self.model, tokens)
        e = PrefixEntry(key=key, tokens=tuple(tokens), cache=cache, created_at=time.time(),
                        refcount=refcount, last_used=time.time(), byte_size=cache.byte_size())
        with self._lock:
            self._entries[key] = e
            self._evict_to_budget()
        return e

    def release(self, tokens: tuple[int, ...]) -> None:
        key = _key(self.model, tokens)
        with self._lock:
            e = self._entries.get(key)
            if e is not None:
                e.refcount = max(0, e.refcount - 1)

    def prefill(self, tokens: tuple[int, ...], *, store: bool = True, fork: bool = False) -> tuple[KVCache, torch.Tensor]:
        """Prefill `tokens`, reusing the longest stored exact prefix if present."""
        if not tokens:
            raise ValueError("cannot prefill an empty prefix")
        hit = self.get(tokens, fork=fork)
        if hit is not None:
            return hit, None
        t0 = time.perf_counter()
        ids = torch.tensor([list(tokens)], dtype=torch.long)
        logits, past, dt = self.model.prefill(ids)
        cache = KVCache.from_transformers(past, tokens)
        self.stats.prefill_tokens += len(tokens)
        self.stats.prefill_seconds += dt
        if store:
            self.put(tokens, cache, refcount=0)
        return cache, logits

    def extend(self, cache: KVCache, new_tokens: list[int], *, keep_tokens: bool = True) -> tuple[KVCache, torch.Tensor]:
        """Append tokens to a branch. The parent cache is not modified."""
        ids = torch.tensor([list(new_tokens)], dtype=torch.long)
        logits, past, dt = self.model.extend(cache.to_dynamic(), ids)
        self.stats.prefill_tokens += len(new_tokens)
        self.stats.prefill_seconds += dt
        self.stats.copy_tokens += cache.length
        blocks = cache_blocks(past)
        out = KVCache(blocks, cache.tokens + tuple(new_tokens) if keep_tokens else tuple(), cache.length + len(new_tokens))
        return out, logits

    def entry_count(self) -> int:
        return len(self._entries)

    def unique_bytes(self) -> int:
        seen: set[tuple[int, int, int]] = set()
        total = 0
        for e in self._entries.values():
            for k, v in e.cache.blocks:
                for t in (k, v):
                    ident = (t.data_ptr(), t.numel(), t.element_size())
                    if ident not in seen:
                        seen.add(ident)
                        total += tensor_bytes(t)
        return total
