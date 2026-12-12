"""Shared-prefix KV-cache qualification (Phase 4, section 8). Real Qwen2.5-0.5B-Instruct, fp32, CPU.

Workload: N branches share a P-token prompt; branch i appends a distinct token, then greedy-decodes S tokens.
Methods (all decode the same N x S tokens):
  hf_dynamic        : standard HF batched generation, DynamicCache, prompt prefilled N times (duplicated KV)
  hf_prefix_reuse   : documented prefix reuse - prefill once, DynamicCache.batch_repeat_interleave(N)
  hf_static_reuse   : strongest HF option - prefill once, copy into a preallocated StaticCache(N, P+S+1)
  cheaprl_segkv     : cheapRL SegmentedCache - prefix stored once, per-branch suffix buffers
  reference         : each branch decoded alone (batch 1), the correctness oracle
One (method, config) per process so peak memory is clean.  Usage:
  python kv_qual.py one N,P,S method      # single measurement, appends a JSON line
  python kv_qual.py sweep                 # all configs x methods (subprocesses), randomized order
"""
from __future__ import annotations

import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "qualification"
ROWS = OUT / "kv_rows.jsonl"
REV = "7ae557604adf67be50417f59c2c2f167def9a775"
# Representative pairwise matrix (time-boxed): group sweep at P=512,S=32; prompt sweep at N=8,S=32;
# continuation sweep at N=8,P=512; one low-sharing case.
CONFIGS = [(4, 512, 32), (8, 512, 32), (16, 512, 32), (32, 512, 32),
           (8, 128, 32), (8, 2048, 32),
           (8, 512, 8), (2, 32, 128)]
# Time-boxed (Phase 4 budget): dropped (1,512,32) (no sharing possible), (8,1024,32), (8,512,128).
REFERENCE_CONFIGS = [(4, 512, 32), (2, 32, 128)]
METHODS = ["hf_dynamic", "hf_prefix_reuse", "hf_static_reuse", "cheaprl_segkv"]


def _proc_mem():
    import psutil
    mi = psutil.Process().memory_info()
    return {"rss_mb": round(mi.rss / 2**20, 1), "peak_wset_mb": round(getattr(mi, "peak_wset", 0) / 2**20, 1),
            "private_mb": round(getattr(mi, "private", 0) / 2**20, 1)}


def _unique_bytes(tensors):
    seen, total = set(), 0
    for t in tensors:
        s = t.untyped_storage()
        if s.data_ptr() not in seen:
            seen.add(s.data_ptr()); total += s.nbytes()
    return total


def _cache_tensors(cache):
    out = []
    for layer in getattr(cache, "layers", []):
        for name in ("keys", "values"):
            t = getattr(layer, name, None)
            if t is not None and hasattr(t, "untyped_storage"):
                out.append(t)
    return out


def one(N, P, S, method, repeats=3):
    import torch
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, DynamicCache, StaticCache
    from cheaprl.inference import segkv
    path = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=REV, local_files_only=True)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa").eval()
    load_s = time.perf_counter() - t0
    mem_model = _proc_mem()
    g = torch.Generator().manual_seed(1000 + P)
    prefix = torch.randint(1000, 30000, (1, P), generator=g)
    first = torch.randint(1000, 30000, (N,), generator=g)
    L = model.config.num_hidden_layers
    Hkv = model.config.num_key_value_heads
    D = model.config.hidden_size // model.config.num_attention_heads
    ideal_bytes = 2 * L * Hkv * D * 4 * (P + N * (S + 1))
    dup_bytes = 2 * L * Hkv * D * 4 * N * (P + S + 1)
    if method == "cheaprl_segkv":
        segkv.register()

    @torch.no_grad()
    def run():
        r = {}
        t = time.perf_counter()
        if method == "reference":
            toks = []
            for i in range(N):
                ids = torch.cat([prefix[0], first[i:i + 1]]).view(1, -1)
                c = DynamicCache(); o = model(input_ids=ids, past_key_values=c, use_cache=True)
                seq = [int(first[i])]; cur = o.logits[:, -1].argmax(-1, keepdim=True)
                for _ in range(S):
                    seq.append(int(cur)); o = model(input_ids=cur, past_key_values=c, use_cache=True)
                    cur = o.logits[:, -1].argmax(-1, keepdim=True)
                toks.append(seq)
            r.update(prefill_s=None, fork_s=None, decode_s=time.perf_counter() - t, tokens=toks, cache_tensors=[])
            r["total_s"] = r["decode_s"]; r["ttft_s"] = None
            return r
        if method == "hf_dynamic":
            ids = torch.cat([prefix.expand(N, P), first.view(N, 1)], 1)
            cache = DynamicCache()
            o = model(input_ids=ids, past_key_values=cache, use_cache=True)
            r["prefill_s"] = time.perf_counter() - t; r["fork_s"] = 0.0
            logits = o.logits[:, -1]
        else:
            pc = DynamicCache()
            model(input_ids=prefix, past_key_values=pc, use_cache=True)
            r["prefill_s"] = time.perf_counter() - t
            tf = time.perf_counter()
            if method == "hf_prefix_reuse":
                pc.batch_repeat_interleave(N); cache = pc
                o = model(input_ids=first.view(N, 1), past_key_values=cache, use_cache=True)
                logits = o.logits[:, -1]
            elif method == "hf_static_reuse":
                cache = StaticCache(config=model.config, max_cache_len=P + S + 1)
                # first update allocates [N, Hkv, P+S+1, D]; write the shared prefix into every row
                for li, layer in enumerate(pc.layers):
                    cache.update(layer.keys.expand(N, -1, -1, -1).contiguous(),
                                 layer.values.expand(N, -1, -1, -1).contiguous(), li,
                                 {"cache_position": torch.arange(P)})
                o = model(input_ids=first.view(N, 1), past_key_values=cache, use_cache=True,
                          cache_position=torch.tensor([P]))
                logits = o.logits[:, -1]
            elif method == "cheaprl_segkv":
                blocks = [(layer.keys, layer.values) for layer in pc.layers]
                model.set_attn_implementation(segkv.ATTN_NAME)
                try:
                    toks, _, cache = segkv.decode_branches(model, blocks, first.tolist(), S + 1)
                finally:
                    model.set_attn_implementation("sdpa")
                r["fork_s"] = None  # fork is inside decode_branches: SegmentedCache() allocation, timed below
                tf2 = time.perf_counter(); segkv.SegmentedCache(blocks, N, S + 2); r["fork_s"] = time.perf_counter() - tf2
                r["decode_s"] = time.perf_counter() - tf
                r["total_s"] = time.perf_counter() - t
                r["ttft_s"] = None
                r["tokens"] = [seq[:S + 1] for seq in toks]
                pb = cache.physical_bytes()
                r["cache_physical_bytes"] = pb["total_allocated_bytes"]; r["cache_used_bytes"] = pb["total_used_bytes"]
                return r
            r["fork_s"] = time.perf_counter() - tf
        td = time.perf_counter()
        cur = logits.argmax(-1, keepdim=True)
        r["ttft_s"] = time.perf_counter() - t
        toks = [[int(first[i])] for i in range(N)]
        for step in range(S):
            for i in range(N):
                toks[i].append(int(cur[i]))
            kw = {}
            if method == "hf_static_reuse":
                kw["cache_position"] = torch.tensor([P + 1 + step])
            o = model(input_ids=cur, past_key_values=cache, use_cache=True, **kw)
            cur = o.logits[:, -1].argmax(-1, keepdim=True)
        r["decode_s"] = time.perf_counter() - td
        r["total_s"] = time.perf_counter() - t
        r["tokens"] = toks
        ts = _cache_tensors(cache)
        r["cache_physical_bytes"] = _unique_bytes(ts)
        return r

    runs = [run() for _ in range(repeats)]
    cold, warm = runs[0], runs[1:] or runs
    med = lambda k: statistics.median(x[k] for x in warm) if warm[0].get(k) is not None else None
    row = {"N": N, "P": P, "S": S, "method": method, "repeats": repeats, "threads": torch.get_num_threads(),
           "load_s": round(load_s, 2), "mem_after_model": mem_model, "mem_end": _proc_mem(),
           "ideal_shared_bytes": ideal_bytes, "duplicated_bytes": dup_bytes,
           "cache_physical_bytes": cold.get("cache_physical_bytes"), "cache_used_bytes": cold.get("cache_used_bytes"),
           "cold": {k: cold.get(k) for k in ("prefill_s", "fork_s", "ttft_s", "decode_s", "total_s")},
           "warm_median": {k: med(k) for k in ("prefill_s", "fork_s", "ttft_s", "decode_s", "total_s")},
           "warm_all_total_s": [x["total_s"] for x in warm],
           "tokens": cold["tokens"], "tokens_stable_across_repeats": all(x["tokens"] == cold["tokens"] for x in runs)}
    wm = row["warm_median"]
    row["decode_tok_per_s"] = N * S / wm["decode_s"] if wm.get("decode_s") else None
    row["rollout_tok_per_s"] = N * S / wm["total_s"] if wm.get("total_s") else None
    import psutil
    row["sys_avail_mb"] = round(psutil.virtual_memory().available / 2**20)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(ROWS, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: row[k] for k in ("N", "P", "S", "method", "warm_median", "cache_physical_bytes")}), flush=True)


def sweep(methods=None, configs=None):
    done = set()
    if ROWS.exists():
        for l in open(ROWS):
            r = json.loads(l)
            if "failed_rc" not in r:
                done.add((r["N"], r["P"], r["S"], r["method"]))
    jobs = [(c, m) for c in (configs or CONFIGS) for m in (methods or METHODS + ["reference"])
            if not (m == "reference" and c not in REFERENCE_CONFIGS) and (*c, m) not in done]
    random.Random(7).shuffle(jobs)  # randomized benchmark order
    for (N, P, S), m in jobs:
        rc = subprocess.run([sys.executable, __file__, "one", f"{N},{P},{S}", m], timeout=3600).returncode
        if rc != 0:
            with open(ROWS, "a") as f:
                f.write(json.dumps({"N": N, "P": P, "S": S, "method": m, "failed_rc": rc}) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "one":
        N, P, S = map(int, sys.argv[2].split(","))
        one(N, P, S, sys.argv[3], repeats=int(os.environ.get("QUAL_REPEATS", "2")))
    else:
        sweep()
