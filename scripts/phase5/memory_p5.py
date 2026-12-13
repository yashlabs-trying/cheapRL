"""Training-memory qualification of the canonical packed loss (Phase 5.5): unchunked vs chunked LM head/log-softmax
vs chunked + activation checkpointing, on Qwen2.5-0.5B fp32 + LoRA r8 (q,k,v,o), one shared-prompt group.
Each (config, variant) runs in a FRESH process (clean peak working set); LoRA gradients are saved and compared.
Usage: python scripts/phase5/memory_p5.py            (driver: all configs, resumable)
       python scripts/phase5/memory_p5.py one N P S variant
Raw: results/phase5/memory_p5.json"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
import psutil
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "phase5" / "memory_p5.json"
GDIR = ROOT / "results" / "phase5" / "memory_grads"
CONFIGS = [(8, 256, 64), (8, 256, 256), (8, 1024, 16)]
VARIANTS = ["unchunked", "chunked", "chunked_ckpt"]
EXTRA = {(8, 256, 64): ["chunked_64m"], (8, 1024, 16): ["chunked_64m"]}  # chunk-size sensitivity (not at 8_256_256)
CHUNK = {"unchunked": None, "chunked": 256 * 2**20, "chunked_ckpt": 256 * 2**20, "chunked_64m": 64 * 2**20}  # recorded runs
REV = "7ae557604adf67be50417f59c2c2f167def9a775"


def one(N, P, S, variant):
    import torch
    sys.path.insert(0, str(ROOT))
    from cheaprl.inference.model import LocalModel
    from cheaprl.training.grpo import GroupData, LOGIT_CHUNK_BYTES, packed_grpo_loss
    from cheaprl.training.lora import inject_lora, lora_parameters
    torch.set_num_threads(4)
    proc = psutil.Process()
    m = LocalModel(revision=REV)
    torch.manual_seed(0)  # BEFORE inject_lora: A is kaiming-initialised from the global RNG
    layers = inject_lora(m.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=8, alpha=16)
    params = lora_parameters(layers)
    for l in layers:  # non-zero B so every LoRA factor gets a gradient
        torch.nn.init.normal_(l.B, std=1e-3)
    if variant == "chunked_ckpt":
        m.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.model.train()
    g = torch.Generator().manual_seed(N * 1000 + P + S)
    prefix = tuple(torch.randint(100, 30000, (P,), generator=g).tolist())
    resps = [tuple(torch.randint(100, 30000, (S,), generator=g).tolist()) for _ in range(N)]
    gd = GroupData(prefix, resps, [(1,) * S] * N, [torch.full((S,), -3.0) for _ in range(N)],
                   [(-1.0) ** i * (1 + 0.1 * i) for i in range(N)])
    base_rss = proc.memory_info().rss
    times = []
    for rep in range(2):
        for p in params:
            p.grad = None
        t0 = time.perf_counter()
        loss, _ = packed_grpo_loss(m.model, gd, chunk_bytes=CHUNK.get(variant, LOGIT_CHUNK_BYTES))
        loss.backward()
        times.append(time.perf_counter() - t0)
    GDIR.mkdir(parents=True, exist_ok=True)
    gvec = torch.cat([p.grad.flatten() for p in params])
    torch.save({"loss": float(loss), "grad": gvec}, GDIR / f"{N}_{P}_{S}_{variant}.pt")
    mi = proc.memory_info()
    print(json.dumps({"loss": float(loss), "step_s": times, "base_rss_mb": base_rss >> 20,
                      "peak_wset_mb": getattr(mi, "peak_wset", mi.rss) >> 20, "T": P + N * S}))


def predicted_mb(N, P, S, variant):
    V = 151936
    act = 1.7 * (P + N * S) if variant != "chunked_ckpt" else 0.25 * (P + N * S)
    logits = (N * S * V * 4 * 3) / 2**20 if variant == "unchunked" else 3 * (CHUNK.get(variant) or 2**28) / 2**20
    return 2400 + act + logits


def main():
    R = json.loads(OUT.read_text()) if OUT.exists() else {"runs": {}}
    for (N, P, S) in CONFIGS:
        for v in VARIANTS + EXTRA.get((N, P, S), []):
            key = f"{N}_{P}_{S}_{v}"
            if key in R["runs"]:
                continue
            avail = psutil.virtual_memory().available >> 20
            pred = predicted_mb(N, P, S, v)
            if pred > avail - int(os.environ.get('MEM_MARGIN_MB', '1200')):
                R["runs"][key] = {"skipped": True, "predicted_mb": round(pred), "available_mb": avail,
                                  "reason": "memory guard: predicted peak would exhaust available memory"}
                print(key, R["runs"][key], flush=True)
                OUT.write_text(json.dumps(R, indent=1)); continue
            t0 = time.time()
            r = subprocess.run([sys.executable, __file__, "one", str(N), str(P), str(S), v], capture_output=True, text=True,
                               timeout=3600)
            line = [l for l in r.stdout.splitlines() if l.startswith("{")]
            R["runs"][key] = {**(json.loads(line[-1]) if line else {"error": r.stderr[-800:]}), "rc": r.returncode,
                              "available_mb_before": avail, "predicted_mb": round(pred), "wall_s": round(time.time() - t0, 1)}
            print(key, R["runs"][key], flush=True)
            OUT.write_text(json.dumps(R, indent=1))
    import torch
    cmp = {}
    for (N, P, S) in CONFIGS:
        files = {v: GDIR / f"{N}_{P}_{S}_{v}.pt" for v in VARIANTS + EXTRA.get((N, P, S), [])}
        ref_v = "unchunked" if files["unchunked"].exists() else "chunked"
        if not files[ref_v].exists():
            continue
        ref = torch.load(files[ref_v])
        for v, f in files.items():
            if v == ref_v or not f.exists():
                continue
            x = torch.load(f)
            cmp[f"{N}_{P}_{S}_{v}_vs_{ref_v}"] = {
                "loss_abs_diff": abs(x["loss"] - ref["loss"]),
                "grad_rel_l2": float((x["grad"] - ref["grad"]).norm() / ref["grad"].norm()),
                "grad_cos": float(torch.dot(x["grad"], ref["grad"]) / (x["grad"].norm() * ref["grad"].norm()))}
    R["equivalence"] = cmp
    OUT.write_text(json.dumps(R, indent=1))
    print(json.dumps(cmp, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        one(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        main()
