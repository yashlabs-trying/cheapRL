"""Problem 3: shared-prefix training attention crossover (Qwen2.5-0.5B + LoRA, CPU fp32).

For each (N branches, P prefix, S suffix) runs one GRPO forward+backward with:
  independent : batched independent rows [prefix+suffix_i] x N (padded batch, SDPA causal)
                -- the reasonably optimized conventional baseline
  dense       : packed tree with dense (T, T) mask
  tree        : packed tree with segmented attention (no mask)
Records forward/backward time, tokens, valid attention pairs, mask bytes, peak
RSS delta, and gradient agreement with the independent path.
Also computes the analytic table for the full matrix (including configs too
large to run here).
"""
from __future__ import annotations

import gc
import json
import sys
import time

import torch

from common import RESULTS, rss_mb, save
from cheaprl.inference.model import LocalModel
from cheaprl.training import tree_attention as ta
from cheaprl.training.grpo_hf import GroupData, _objective, packed_grpo_loss, _token_logprobs
from cheaprl.training.lora import inject_lora, lora_parameters


def batched_independent_loss(hf, gd: GroupData, temperature=1.0):
    """Conventional baseline: one padded batch of N independent sequences."""
    P = len(gd.prefix)
    S = max(len(r) for r in gd.responses)
    rows = [list(gd.prefix) + list(r) + [0] * (S - len(r)) for r in gd.responses]
    h = hf.model(input_ids=torch.tensor(rows)).last_hidden_state   # causal; right padding is harmless
    lps = []
    for i, r in enumerate(gd.responses):
        lps.append(_token_logprobs(hf.lm_head, h[i, P - 1:P - 1 + len(r)], torch.tensor(r), temperature))
    return _objective(lps, gd, 0.2, None, gd.ntok(), 0.0)


def run(model, layers, N, P, S, seed=0, modes=None):
    g = torch.Generator().manual_seed(seed)
    prefix = tuple(torch.randint(100, 5000, (P,), generator=g).tolist())
    resp = [tuple(torch.randint(100, 5000, (S,), generator=g).tolist()) for _ in range(N)]
    old = [torch.full((S,), -3.0, dtype=torch.float64) for _ in range(N)]
    adv = [(-1.0) ** i for i in range(N)]
    gd = GroupData(prefix, resp, [tuple([1] * S)] * N, old, adv)
    params = lora_parameters(layers)
    out = {"N": N, "P": P, "S": S, **ta.attention_pairs(P, N, S)}
    grads = {}
    for mode in (modes or ("independent", "tree", "dense")):
        if mode == "dense" and (P + N * S) ** 2 * 4 > 1.5e9:
            out[mode] = {"skipped": "dense mask would exceed 1.5 GB"}
            continue
        for p in params:
            p.grad = None
        gc.collect()
        r0 = rss_mb()
        t0 = time.perf_counter()
        if mode == "independent":
            loss, _ = batched_independent_loss(model.model, gd)
        else:
            loss, _ = packed_grpo_loss(model.model, gd, mode=mode)
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        r1 = rss_mb()
        grads[mode] = torch.cat([p.grad.flatten() for p in params])
        out[mode] = {"forward_s": round(t1 - t0, 4), "backward_s": round(t2 - t1, 4), "total_s": round(t2 - t0, 4),
                     "rss_delta_mb": round(r1 - r0, 1), "loss": float(loss)}
    ref = grads.get("independent")
    for mode in ("tree", "dense"):
        if mode in grads and ref is not None:
            out[mode]["grad_max_abs_vs_independent"] = float((grads[mode] - ref).abs().max())
            out[mode]["grad_rel_vs_independent"] = float((grads[mode] - ref).norm() / ref.norm())
            out[mode]["speedup_vs_independent"] = round(out["independent"]["total_s"] / out[mode]["total_s"], 3)
    return out


def main():
    model = LocalModel()
    layers = inject_lora(model.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=8, alpha=16)
    ta.register()
    # make LoRA B nonzero so gradients flow to A as well
    with torch.no_grad():
        for l in layers:
            l.B.normal_(0, 1e-3)
    analytic = []
    for N in (2, 4, 8, 16, 32):
        for P in (64, 256, 1024, 2048):
            for S in (16, 64, 256):
                a = ta.attention_pairs(P, N, S)
                a.update({"N": N, "P": P, "S": S,
                          "tree_vs_independent_pairs": a["logical_tree"] / a["independent"],
                          "dense_vs_independent_pairs": a["dense_packed_evaluated"] / a["independent"],
                          "token_ratio": a["packed_tokens"] / a["independent_tokens"]})
                analytic.append(a)
    plan = [(2, 64, 16), (8, 64, 16), (8, 256, 16), (8, 256, 64), (16, 256, 16), (32, 64, 16),
            (4, 1024, 16), (8, 1024, 16), (16, 1024, 16), (8, 256, 256), (32, 256, 16), (4, 64, 256)]
    if len(sys.argv) > 2 and sys.argv[1] == "one":
        # one config per process: a crash (e.g. OOM) is recorded, not fatal to the sweep
        N, P, S = (int(x) for x in sys.argv[2].split(","))
        modes = sys.argv[3].split(",") if len(sys.argv) > 3 else None
        run(model, layers, 2, 16, 4)
        r = run(model, layers, N, P, S, modes=modes)
        r["peak_rss_mb"] = rss_mb()
        import psutil
        mi = psutil.Process().memory_info()
        r["process_peak_wset_mb"] = round(getattr(mi, "peak_wset", 0) / 2**20, 1)
        with open(RESULTS / "tree_attention_rows.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)
        return
    save("tree_attention_analytic.json", {"analytic": analytic})
    return
    rows = []
    run(model, layers, 2, 16, 4)  # warm-up
    for N, P, S in plan:
        r = run(model, layers, N, P, S)
        rows.append(r)
        print(json.dumps({k: r[k] for k in ("N", "P", "S")}),
              {m: (r[m].get("total_s"), r[m].get("rss_delta_mb"), r[m].get("grad_rel_vs_independent"))
               for m in ("independent", "tree", "dense") if isinstance(r.get(m), dict)}, flush=True)
    save("tree_attention_bench.json", {"rows": rows, "analytic": analytic, "peak_rss_mb": rss_mb()})


if __name__ == "__main__":
    main()
