"""Problem 5: does prefix-affinity scheduling change anything real?

Part A (reproduce): the frozen simulator, FCFS vs affinity, on the original
workload plus capacity-limited variants; record whether execution ORDER of
requests actually differs between policies.

Part B (real model): K prompt families x R requests each, arriving
interleaved (A1 B1 C1 A2 B2 C2 ...), served through the real PrefixCache with
a token budget that holds about one prefix. Policies:
  fcfs     : arrival order
  grouped  : requests known to share a prefix are batched (one prefill + R
             continuations) -- what cheapRL's group rollouts already do
  affinity : bounded reordering window W=4 by longest shared prefix with the
             most recently cached entry
Measures real prefill tokens, wall time, evictions, and per-request wait.
"""
from __future__ import annotations

import json
import statistics
import time

import torch

from common import rss_mb, save
import legacy_affinity_sim as scheduler
from cheaprl.inference.kv import PrefixCache
from cheaprl.inference.model import LocalModel


def part_a():
    base = tuple(range(140))
    out = {}
    for cap in (5000, 400, 200):
        reqs = [scheduler.Request(f"r{i}", base[:120] + (i % 7, i % 11), arrival=i * 0.01, decode_tokens=8)
                for i in range(48)]
        f = scheduler.simulate(reqs, policy="fcfs", cache_capacity=cap)
        a = scheduler.simulate(reqs, policy="affinity", cache_capacity=cap)
        out[f"original_cap{cap}"] = {"fcfs": f.as_dict(), "affinity": a.as_dict()}
    # interleaved families with tight capacity: the only regime where order could matter
    fams = [tuple(range(k * 1000, k * 1000 + 150)) for k in range(4)]
    reqs = [scheduler.Request(f"r{i}", fams[i % 4] + (i,), arrival=0.0, decode_tokens=8) for i in range(32)]
    for cap in (200, 700):
        f = scheduler.simulate(reqs, policy="fcfs", cache_capacity=cap, batch=8)
        a = scheduler.simulate(reqs, policy="affinity", cache_capacity=cap, batch=8)
        out[f"interleaved_cap{cap}"] = {"fcfs": f.as_dict(), "affinity": a.as_dict()}
    return out


def serve(model, order, budget_tokens):
    pc = PrefixCache(model, budget_tokens=budget_tokens)
    t0 = time.perf_counter()
    waits = []
    for fam_tokens, suffix in order:
        tw = time.perf_counter()
        cache, _ = pc.prefill(fam_tokens, store=True)
        _kv, _lg = pc.extend(cache, suffix)
        waits.append(time.perf_counter() - t0)
    wall = time.perf_counter() - t0
    s = pc.stats.as_dict()
    return {"wall_s": round(wall, 3), "prefill_tokens": s["prefill_tokens"], "hits": s["hits"],
            "misses": s["misses"], "evictions": s["evicted_entries"],
            "completion_p50_s": round(statistics.median(waits), 3), "completion_max_s": round(max(waits), 3)}


def part_b(model):
    texts = [
        "You are debugging a flaky integration test in a payment service. Logs show intermittent timeouts.",
        "You are optimizing a data loader that spends most of its time decoding JPEG images on one core.",
        "You are reviewing a pull request that changes the retry policy of a distributed job scheduler.",
    ]
    fams = [tuple(model.apply_chat_template([{"role": "user", "content": (t + " ") * 6}])) for t in texts]
    R = 4
    suffixes = [model.encode(f" Step {i}: inspect") for i in range(R)]
    arrivals = [(fams[k], suffixes[i]) for i in range(R) for k in range(len(fams))]  # interleaved
    budget = max(len(f) for f in fams) + 8
    grouped = sorted(arrivals, key=lambda x: fams.index(x[0]))
    # bounded affinity: window of 4 pending requests, prefer the family just served
    pending, aff, last = list(arrivals), [], None
    while pending:
        window = pending[:4]
        pick = next((x for x in window if x[0] == last), window[0])
        pending.remove(pick); aff.append(pick); last = pick[0]
    res = {}
    for rep in range(2):
        for name, order in (("fcfs", arrivals), ("grouped", grouped), ("affinity_w4", aff)):
            r = serve(model, order, budget)
            res.setdefault(name, []).append(r)
            print(name, r, flush=True)
    return {"prefix_tokens": [len(f) for f in fams], "requests": len(arrivals), "budget_tokens": budget,
            "orders_differ": {"grouped_vs_fcfs": grouped != arrivals, "affinity_vs_fcfs": aff != arrivals},
            "results": res}


if __name__ == "__main__":
    a = part_a()
    print(json.dumps(a, indent=0)[:2000])
    model = LocalModel()
    b = part_b(model)
    save("scheduler_qual.json", {"simulator": a, "real_model": b, "peak_rss_mb": rss_mb()})
