"""Attention / packed-training qualification (Phase 4, section 9). Real Qwen2.5-0.5B fp32, LoRA r8 (q,k,v,o).

  python attention_qual.py profile N,P,S mode      # per-component timing + torch.profiler top ops
  python attention_qual.py memory  N,P,S mode [chunk]  # RSS / peak working set before+after each stage
One configuration per process (clean peak memory). Appends to results/qualification/attention_rows.jsonl.

Chunked-loss experiment (`chunk` > 0): the lm_head + log-softmax over scored positions is computed in chunks under
torch.utils.checkpoint, so the [scored_tokens x 151936] logits never exist at once (recomputed in backward).
Gradients are compared with the unchunked path in the same process.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cheaprl.inference.model import LocalModel  # noqa: E402
from cheaprl.training import grpo_hf  # noqa: E402
from cheaprl.training import tree_attention as ta  # noqa: E402
from cheaprl.training.grpo_hf import GroupData, _objective, _token_logprobs  # noqa: E402
from cheaprl.training.lora import inject_lora, lora_parameters  # noqa: E402
from cheaprl.training.tree_pack import pack_shared  # noqa: E402

OUT = ROOT / "results" / "qualification" / "attention_rows.jsonl"


def mem():
    mi = psutil.Process().memory_info()
    return {"rss_mb": round(mi.rss / 2**20, 1), "peak_wset_mb": round(getattr(mi, "peak_wset", 0) / 2**20, 1),
            "sys_avail_mb": round(psutil.virtual_memory().available / 2**20)}


def setup():
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    lm = LocalModel()
    layers = inject_lora(lm.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=8, alpha=16)
    with torch.no_grad():
        for l in layers:
            l.B.normal_(0, 1e-3)
    ta.register()
    return lm.model, lora_parameters(layers)


def group(N, P, S, seed=0):
    g = torch.Generator().manual_seed(seed)
    prefix = tuple(torch.randint(100, 5000, (P,), generator=g).tolist())
    resp = [tuple(torch.randint(100, 5000, (S,), generator=g).tolist()) for _ in range(N)]
    old = [torch.full((S,), -3.0, dtype=torch.float64) for _ in range(N)]
    return GroupData(prefix, resp, [tuple([1] * S)] * N, old, [(-1.0) ** i for i in range(N)])


def positions(batch):
    p = batch.prefix_len
    pos, tgt, spans = [], [], []
    for i, (s, e) in enumerate(batch.slices):
        start = len(pos)
        pos.append(p - 1); tgt.append(batch.first_targets[i])
        pos.extend(range(s, e - 1)); tgt.extend(batch.input_ids[0, s + 1:e].tolist())
        spans.append((start, len(pos)))
    return torch.tensor(pos), torch.tensor(tgt), spans


def chunked_logprobs(lm_head, h, tgt, T, chunk):
    from torch.utils.checkpoint import checkpoint
    outs = [checkpoint(_token_logprobs, lm_head, h[i:i + chunk], tgt[i:i + chunk], T, use_reentrant=False)
            for i in range(0, h.shape[0], chunk)]
    return torch.cat(outs)


def staged(model, gd, mode, chunk=0, record=None):
    """Run the packed GRPO loss stage by stage; record(stage) is called after each."""
    rec = record or (lambda s: None)
    t = {}
    t0 = time.perf_counter()
    if mode == "tree":
        batch, layout = ta.pack_tree(gd.prefix, gd.branches(), 0)
    else:
        batch = pack_shared(gd.prefix, gd.branches(), dtype=torch.float32)
    t["mask_construction"] = time.perf_counter() - t0; rec("pack_mask")
    t0 = time.perf_counter()
    if mode == "tree":
        hidden = ta.tree_hidden(model, batch, layout)[0]
    else:
        hidden = model.model(input_ids=batch.input_ids, attention_mask=batch.attn_bias,
                             position_ids=batch.positions).last_hidden_state[0]
    t["forward_trunk"] = time.perf_counter() - t0; rec("forward_trunk")
    pos, tgt, spans = positions(batch)
    t0 = time.perf_counter()
    h = hidden[pos]
    lp = chunked_logprobs(model.lm_head, h, tgt, 1.0, chunk) if chunk else _token_logprobs(model.lm_head, h, tgt, 1.0)
    t["lm_head_logsoftmax_fwd"] = time.perf_counter() - t0; rec("lm_head_logsoftmax")
    lps = [lp[a:b] for a, b in spans]
    t0 = time.perf_counter()
    loss, _ = _objective(lps, gd, 0.2, None, gd.ntok(), 0.0)
    t["objective"] = time.perf_counter() - t0; rec("objective")
    del hidden, h, lp, lps
    t0 = time.perf_counter()
    loss.backward()
    t["backward"] = time.perf_counter() - t0; rec("backward")
    return loss, t


def module_timers(model):
    acc = {"attention": 0.0, "mlp": 0.0}
    start = {}
    hs = []
    for name, m in model.named_modules():
        kind = "attention" if name.endswith("self_attn") else "mlp" if name.endswith(".mlp") else None
        if kind:
            hs.append(m.register_forward_pre_hook(lambda mod, a, k=kind: start.__setitem__(id(mod), time.perf_counter())))
            hs.append(m.register_forward_hook(lambda mod, a, o, k=kind: acc.__setitem__(k, acc[k] + time.perf_counter() - start[id(mod)])))
    return acc, hs


def profile(N, P, S, mode):
    model, params = setup()
    gd = group(N, P, S)
    staged(model, group(2, 16, 4), mode)  # warm-up
    opt = torch.optim.AdamW(params, lr=1e-5)
    reps = []
    for _ in range(2):
        for p in params:
            p.grad = None
        acc, hs = module_timers(model)
        loss, t = staged(model, gd, mode)
        for h in hs:
            h.remove()
        t0 = time.perf_counter(); opt.step(); t["optimizer"] = time.perf_counter() - t0
        t["attention_fwd"] = acc["attention"]; t["mlp_fwd"] = acc["mlp"]
        t["total"] = sum(v for k, v in t.items() if k not in ("attention_fwd", "mlp_fwd"))
        reps.append(t)
    from torch.profiler import ProfilerActivity, profile as tprof
    for p in params:
        p.grad = None
    with tprof(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
        staged(model, gd, mode)
    table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=18)
    trace = ROOT / "results" / "qualification" / f"trace_{mode}_{N}_{P}_{S}.json"
    prof.export_chrome_trace(str(trace))
    row = {"kind": "profile", "N": N, "P": P, "S": S, "mode": mode, "T": P + N * S, "threads": torch.get_num_threads(),
           "timings_s": reps[-1], "timings_first_s": reps[0], "profiler_top": table, "trace": trace.name, "mem": mem()}
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(table)
    print(json.dumps({k: round(v, 3) for k, v in reps[-1].items()}))


def memory(N, P, S, mode, chunk):
    model, params = setup()
    gc.collect()
    stages = [("after_model_load", mem())]
    gd = group(N, P, S)
    need = 4 * N * S * model.config.vocab_size * 4  # logits + /T copy + exp buffer + grad, fp32
    avail = psutil.virtual_memory().available
    if chunk == 0 and need > 0.8 * avail:  # stop gracefully instead of exhausting memory
        row = {"kind": "memory", "N": N, "P": P, "S": S, "mode": mode, "chunk": 0, "skipped": True,
               "reason": f"predicted unchunked logit memory {need / 2**30:.2f} GiB > 80% of available {avail / 2**30:.2f} GiB",
               "stages": stages}
        with open(OUT, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(row["reason"]); return
    loss, t = staged(model, gd, mode, chunk=chunk, record=lambda s: stages.append((s, mem())))
    g_chunk = torch.cat([p.grad.flatten() for p in params]).clone()
    row = {"kind": "memory", "N": N, "P": P, "S": S, "mode": mode, "chunk": chunk, "T": P + N * S,
           "scored_tokens": N * S, "logits_bytes_analytic": N * S * model.config.vocab_size * 4,
           "dense_mask_bytes_analytic": 4 * (P + N * S) ** 2, "stages": stages, "timings_s": t, "loss": float(loss)}
    if chunk and need < 0.6 * psutil.virtual_memory().available:  # compare with unchunked only if it fits
        for p in params:
            p.grad = None
        gc.collect()
        try:
            loss2, _ = staged(model, gd, mode, chunk=0)
            g_full = torch.cat([p.grad.flatten() for p in params])
            row["chunk_vs_full"] = {"loss_abs": abs(float(loss) - float(loss2)),
                                    "grad_rel": float((g_chunk - g_full).norm() / g_full.norm())}
        except RuntimeError as e:  # unchunked may not fit
            row["chunk_vs_full"] = {"error": str(e)[:200]}
        row["peak_after_full_mb"] = mem()
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: row[k] for k in ("N", "P", "S", "mode", "chunk")}), [(s, m["peak_wset_mb"], m["rss_mb"]) for s, m in stages],
          row.get("chunk_vs_full"))


if __name__ == "__main__":
    N, P, S = map(int, sys.argv[2].split(","))
    if sys.argv[1] == "profile":
        profile(N, P, S, sys.argv[3])
    else:
        memory(N, P, S, sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
