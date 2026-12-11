"""Three prompt-construction strategies, measured against the real model.

The dialogue is scripted so the *only* difference between strategies is how the
prompt is constructed and where the KV reuse happens. The model is still really
run; nothing is mocked. Actions are fixed text, not model samples, so branch
divergence cannot contaminate the comparison.

  A. sliding window      rebuild system+task+last-k steps every turn, no cache
  B. append-only         stable token prefix, extend the KV cache each turn
  C. checkpointed        compact old history periodically, reuse between
                         compactions, rebuild at each compaction

A `prefix_stable` check verifies that appending a message only adds tokens. If
the chat template is not prefix-stable, the strategy falls back to a rebuild and
counts the fallback; it never reuses a KV cache for different tokens.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from .kv import KVCache, PrefixCache, unique_cache_bytes
from .model import LocalModel


@dataclass
class Scenario:
    system: str
    task: str
    steps: list[tuple[str, str]]  # (assistant action, tool observation)


@dataclass
class TurnRecord:
    turn: int
    context_tokens: int
    computed_tokens: int
    reused_tokens: int
    rebuilt: bool
    kv_retained_bytes: int
    kv_copied_tokens: int
    tokenize_s: float = 0.0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    step_s: float = 0.0


@dataclass
class StrategyResult:
    name: str
    turns: list[TurnRecord] = field(default_factory=list)
    fallbacks: int = 0

    def summary(self) -> dict:
        n = len(self.turns)
        if not n:
            return {"name": self.name}
        return {
            "name": self.name,
            "turns": n,
            "total_context_tokens": sum(t.context_tokens for t in self.turns),
            "total_computed_tokens": sum(t.computed_tokens for t in self.turns),
            "total_reused_tokens": sum(t.reused_tokens for t in self.turns),
            "prefill_reduction_vs_sliding": None,
            "peak_context_tokens": max(t.context_tokens for t in self.turns),
            "mean_prefill_s": sum(t.prefill_s for t in self.turns) / n,
            "total_prefill_s": sum(t.prefill_s for t in self.turns),
            "total_decode_s": sum(t.decode_s for t in self.turns),
            "peak_kv_retained_bytes": max(t.kv_retained_bytes for t in self.turns),
            "total_kv_copied_tokens": sum(t.kv_copied_tokens for t in self.turns),
            "rebuilds": sum(1 for t in self.turns if t.rebuilt),
            "fallbacks": self.fallbacks,
        }

    def to_dict(self) -> dict:
        return {"summary": self.summary(), "turns": [t.__dict__ for t in self.turns]}


def _decode(model: LocalModel, cache: KVCache, n: int) -> tuple[float, int]:
    t0 = time.perf_counter()
    produced = 0
    for _ in range(n):
        logits, past, _dt = model.extend(cache.to_dynamic(), torch.tensor([[1]]))
        tok = int(logits[0, -1].argmax())
        cache = KVCache.from_transformers(past, cache.tokens + (tok,))
        produced += 1
    return time.perf_counter() - t0, produced


def _steps_text(steps: list[tuple[str, str]]) -> str:
    return "\n".join(f"Step {i + 1}: {a}\nObservation: {o}" for i, (a, o) in enumerate(steps))


def run_strategy(model: LocalModel, scenario: Scenario, strategy: str, *,
                 decode_tokens: int = 3, window: int = 4,
                 compact_every: int = 6, compact_keep: int = 3,
                 compact_tokens: int = 1200, budget_tokens: Optional[int] = None) -> StrategyResult:
    if strategy not in ("sliding", "append", "compact"):
        raise ValueError(strategy)
    result = StrategyResult(strategy)
    cache_mgr = PrefixCache(model, budget_tokens=budget_tokens)
    cache: Optional[KVCache] = None
    prev_ids: Optional[list[int]] = None
    history: list[tuple[str, str]] = []

    for turn, (action, obs) in enumerate(scenario.steps):
        history.append((action, obs))
        rebuilt = False
        recomputed = 0
        reused = 0
        copied = 0
        retained = 0
        turn_cache: Optional[KVCache] = None

        if strategy == "sliding":
            msgs = [
                {"role": "system", "content": scenario.system},
                {"role": "user", "content": (
                    f"Task: {scenario.task}\n\nRecent steps:\n{_steps_text(history[-window:])}\n\nNext action?"
                )},
            ]
            _tt = time.perf_counter()
            ids = model.apply_chat_template(msgs)
            tokenize_s = time.perf_counter() - _tt
            _pt = time.perf_counter()
            logits, past, dt = model.prefill(torch.tensor([ids]))
            dt = time.perf_counter() - _pt
            turn_cache = KVCache.from_transformers(past, tuple(ids))
            recomputed = len(ids)
            rebuilt = turn > 0
            prev_ids = ids

        else:
            rebuild = cache is None
            if strategy == "compact":
                rebuild = rebuild or (turn % compact_every == 0) or len(prev_ids or []) > compact_tokens
            if strategy == "compact" and rebuild:
                old = history[:-compact_keep] if len(history) > compact_keep else []
                summary = ""
                if old:
                    summary = (f"Earlier: {len(old)} steps completed. "
                               f"Last observation there: {old[-1][1][:80]}")
                msgs = [{"role": "system", "content": scenario.system},
                        {"role": "user", "content": f"Task: {scenario.task}\n\n{summary}"}]
                for a, o in history[-compact_keep:]:
                    msgs.append({"role": "assistant", "content": a})
                    msgs.append({"role": "user", "content": o})
            elif strategy == "append" and rebuild:
                msgs = [{"role": "system", "content": scenario.system},
                        {"role": "user", "content": f"Task: {scenario.task}"}]
                for a, o in history:
                    msgs.append({"role": "assistant", "content": a})
                    msgs.append({"role": "user", "content": o})
            else:
                msgs = list(local_msgs) if "local_msgs" in locals() else [
                    {"role": "system", "content": scenario.system},
                    {"role": "user", "content": f"Task: {scenario.task}"},
                ]
                # append only this turn's transition to the stable message list
                msgs = msgs + [{"role": "assistant", "content": action},
                               {"role": "user", "content": obs}]

            local_msgs = msgs
            _tt = time.perf_counter()
            ids = model.apply_chat_template(msgs)
            tokenize_s = time.perf_counter() - _tt
            _pt = time.perf_counter()
            prefill_ok = True
            if cache is not None and prev_ids is not None and ids[: len(prev_ids)] == prev_ids:
                delta = ids[len(prev_ids):]
                cache, logits = cache_mgr.extend(cache, delta)
                recomputed = len(delta)
                reused = len(prev_ids)
                copied = cache.length
            else:
                cache, logits = cache_mgr.prefill(tuple(ids))
                recomputed = len(ids)
                reused = 0
                rebuilt = rebuilt or turn > 0
                if turn > 0 and strategy == "append":
                    result.fallbacks += 1
            dt = time.perf_counter() - _pt
            prev_ids = ids
            retained = unique_cache_bytes(cache.blocks)
            turn_cache = cache

        dec = turn_cache.fork() if turn_cache is not None else None
        t0 = time.perf_counter()
        for _ in range(decode_tokens):
            lg, p, _d = model.extend(dec.to_dynamic(), torch.tensor([[1]]))
            dec = KVCache.from_transformers(p, dec.tokens + (int(lg[0, -1].argmax()),))
        decode_s = time.perf_counter() - t0

        result.turns.append(TurnRecord(
            turn=turn, context_tokens=len(prev_ids), computed_tokens=recomputed,
            reused_tokens=reused, rebuilt=rebuilt, kv_retained_bytes=retained,
            kv_copied_tokens=copied, tokenize_s=tokenize_s, prefill_s=dt, decode_s=decode_s,
            step_s=tokenize_s + dt + decode_s,
        ))

    return result


def compare_strategies(model: LocalModel, scenario: Scenario, *, decode_tokens: int = 3,
                       window: int = 4, compact_every: int = 6, compact_keep: int = 3) -> dict:
    runs = {}
    for s in ("sliding", "append", "compact"):
        runs[s] = run_strategy(model, scenario, s, decode_tokens=decode_tokens, window=window,
                               compact_every=compact_every, compact_keep=compact_keep)
    base = runs["sliding"].summary()["total_computed_tokens"]
    out = {}
    for name, r in runs.items():
        d = r.to_dict()
        if name != "sliding":
            t = d["summary"]["total_computed_tokens"]
            d["summary"]["prefill_reduction_vs_sliding"] = 1 - t / base if base else 0.0
        out[name] = d
    return out
