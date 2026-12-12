"""Problem 2: sustained shared-prefix KV on Qwen2.5-0.5B (CPU, fp32).

Conditions, all decoding N branches greedily from one shared prefix:
  hf_batched : current cheapRL path -- fork prefix KV, concatenate to batch N
               (DynamicCache), decode with SDPA. Prefix copied N times and
               re-concatenated on every step.
  segmented  : SegmentedCache -- prefix stored once, private suffix buffers,
               exact LSE-merged attention.
  reference  : independent per-branch decode with a fresh DynamicCache
               (correctness oracle; run on a subset).

Physical bytes are unique tensor storages (data_ptr de-duplicated), not
logical references.
"""
from __future__ import annotations

import gc
import json
import sys
import time

import torch

from common import rss_mb, save
from cheaprl.inference import segkv
from cheaprl.inference.kv import cache_blocks, make_dynamic_cache
from cheaprl.inference.model import LocalModel


def unique_bytes(tensors) -> int:
    seen, tot = set(), 0
    for t in tensors:
        st = t.untyped_storage()
        key = st.data_ptr()
        if key not in seen:
            seen.add(key)
            tot += st.nbytes()
    return tot


def kv_bytes_formula(L, H, D, T, B=4):
    return 2 * L * H * D * T * B


def make_prefix(model, P):
    base = ("You are reviewing a distributed training system. The scheduler assigns rollouts to workers, "
            "the trainer consumes trajectories, and the cache stores shared prompt state. ") * 64
    ids = model.encode(base)[:P]
    return ids


@torch.no_grad()
def hf_batched(model, blocks, first, steps):
    N = len(first)
    t0 = time.perf_counter()
    cat = [(k.expand(N, -1, -1, -1).contiguous(), v.expand(N, -1, -1, -1).contiguous()) for k, v in blocks]
    dc = make_dynamic_cache(cat)
    fork_s = time.perf_counter() - t0
    cur = torch.tensor(first).view(N, 1)
    toks = [[t] for t in first]
    logits, step_s = [], []
    for _ in range(steps):
        t1 = time.perf_counter()
        out = model.model(input_ids=cur, past_key_values=dc, use_cache=True)
        step_s.append(time.perf_counter() - t1)
        dc = out.past_key_values
        lg = out.logits[:, -1].float()
        logits.append(lg)
        cur = torch.argmax(lg, -1).view(N, 1)
        for i in range(N):
            toks[i].append(int(cur[i]))
    mem = unique_bytes([t for k, v in cache_blocks(dc) for t in (k, v)])
    return toks, logits, {"fork_s": fork_s, "decode_s": sum(step_s), "step_s_mean": sum(step_s) / len(step_s),
                          "physical_kv_bytes": mem}


@torch.no_grad()
def segmented(model, blocks, first, steps):
    hf = model.model
    prev = hf.config._attn_implementation
    hf.set_attn_implementation(segkv.ATTN_NAME)
    try:
        N = len(first)
        t0 = time.perf_counter()
        cache = segkv.SegmentedCache(blocks, N, steps + 1)
        fork_s = time.perf_counter() - t0
        P = cache.P
        cur = torch.tensor(first).view(N, 1)
        toks = [[t] for t in first]
        logits, step_s = [], []
        for s in range(steps):
            t1 = time.perf_counter()
            out = hf(input_ids=cur, position_ids=torch.full((N, 1), P + s), past_key_values=cache,
                     attention_mask={"full_attention": None}, use_cache=True)
            step_s.append(time.perf_counter() - t1)
            lg = out.logits[:, -1].float()
            logits.append(lg)
            cur = torch.argmax(lg, -1).view(N, 1)
            for i in range(N):
                toks[i].append(int(cur[i]))
        pb = cache.physical_bytes()
        mem = unique_bytes([t for kv in cache.prefix for t in kv] + cache.sk + cache.sv)
        # prefix storage must be the original tensors (no copy)
        shared = all(cache.prefix[i][0].data_ptr() == blocks[i][0].data_ptr() for i in range(len(blocks))) \
            or all(cache.prefix[i][0].untyped_storage().data_ptr() == blocks[i][0].untyped_storage().data_ptr()
                   for i in range(len(blocks)))
    finally:
        hf.set_attn_implementation(prev)
    return toks, logits, {"fork_s": fork_s, "decode_s": sum(step_s), "step_s_mean": sum(step_s) / len(step_s),
                          "physical_kv_bytes": mem, "allocated": pb, "prefix_storage_shared": shared}


@torch.no_grad()
def reference(model, prefix_ids, first, steps):
    toks, logits = [], []
    for t in first:
        out = model.model(input_ids=torch.tensor([prefix_ids + [t]]), use_cache=True)
        dc, seq, lgs = out.past_key_values, [t], []
        lg = out.logits[0, -1].float()
        for _ in range(steps):
            lgs.append(lg)
            nxt = int(torch.argmax(lg))
            seq.append(nxt)
            o = model.model(input_ids=torch.tensor([[nxt]]), past_key_values=dc, use_cache=True)
            dc, lg = o.past_key_values, o.logits[0, -1].float()
        toks.append(seq)
        logits.append(lgs)
    return toks, logits


def main():
    model = LocalModel()
    segkv.register()
    info = model.info
    rows = []
    configs = []
    for P in (64, 512):
        for N in (2, 4, 8, 16, 32):
            for steps in (1, 8, 32, 128):
                if N * steps > 32 * 32 and P == 64:
                    continue
                configs.append((P, N, steps))
    configs = [c for c in configs if not (c[2] == 128 and c[1] > 8)]
    pre_cache = {}
    for P, N, steps in configs:
        if P not in pre_cache:
            ids = make_prefix(model, P)
            t0 = time.perf_counter()
            out = model.model(input_ids=torch.tensor([ids]), use_cache=True)
            pre_cache[P] = (ids, cache_blocks(out.past_key_values), out.logits[0, -1], time.perf_counter() - t0)
        ids, blocks, last, prefill_s = pre_cache[P]
        first = torch.topk(last, N).indices.tolist()
        gc.collect()
        r0 = rss_mb()
        a_toks, a_lg, a = hf_batched(model, blocks, first, steps)
        r1 = rss_mb()
        b_toks, b_lg, b = segmented(model, blocks, first, steps)
        r2 = rss_mb()
        diff = max(float((x - y).abs().max()) for x, y in zip(a_lg, b_lg))
        same_tokens = a_toks == b_toks
        S = steps + 1
        ideal_shared = kv_bytes_formula(info.layers, info.kv_heads, info.head_dim, P) + \
            N * kv_bytes_formula(info.layers, info.kv_heads, info.head_dim, S)
        indep = N * kv_bytes_formula(info.layers, info.kv_heads, info.head_dim, P + S)
        row = {"P": P, "N": N, "steps": steps, "prefill_s": round(prefill_s, 4),
               "hf_batched": a, "segmented": b,
               "theory_independent_bytes": indep, "theory_ideal_shared_bytes": ideal_shared,
               "physical_reduction_vs_hf": 1 - b["physical_kv_bytes"] / a["physical_kv_bytes"],
               "decode_speedup_vs_hf": a["decode_s"] / b["decode_s"],
               "max_logit_diff_vs_hf": diff, "greedy_tokens_equal": same_tokens,
               "rss_delta_mb": {"hf": round(r1 - r0, 1), "seg": round(r2 - r1, 1)}}
        if N <= 4 and steps <= 32:
            r_toks, r_lg = reference(model, ids, first, steps)
            row["max_logit_diff_vs_reference"] = max(
                float((r_lg[i][s] - b_lg[s][i]).abs().max()) for i in range(N) for s in range(steps))
            row["reference_tokens_equal"] = r_toks == b_toks
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                          if k not in ("hf_batched", "segmented")}),
              "hf", round(a["decode_s"], 3), a["physical_kv_bytes"], "seg", round(b["decode_s"], 3),
              b["physical_kv_bytes"], flush=True)
    save("kv_persistent.json", {"model": info.__dict__, "rows": rows, "peak_rss_mb": rss_mb()})


if __name__ == "__main__":
    main()
