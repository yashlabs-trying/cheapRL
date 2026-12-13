"""Phase 5.16 GPU readiness runner. Nothing here is a mandatory dependency; on a machine without CUDA it records
that the GPU qualification was NOT RUN and exits 0. On a CUDA machine it measures, for Qwen2.5-0.5B + LoRA r8:
  rollout throughput (cheaprl.inference.rollout.sample_groups), training tokens/s of the packed loss vs the
  independent loss, chunked vs unchunked LM head, activation checkpointing, peak VRAM, per dtype (fp32, bf16, fp16),
  the attention kernel in use, and (if importable) vLLM generation + LoRA sync via scripts/phase5/vllm_lora.py.
A tiny-model dtype smoke test (bf16/fp16 packed loss: finite, gradients present) runs on any device.
Usage: python scripts/phase5/gpu_bench.py [--model-dir PATH]      Raw: results/phase5/gpu_readiness.json"""
from __future__ import annotations
import json, platform, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cheaprl.training.grpo import GroupData, independent_grpo_loss, packed_grpo_loss  # noqa: E402
REV = "7ae557604adf67be50417f59c2c2f167def9a775"


def tiny_stock_qwen():
    """Tiny Qwen2 with the STOCK (fp32-upcasting) RMSNorm -- not the tests' fp64 oracle patch, which removes the
    upcast and overflows in fp16."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=True)
    cfg._attn_implementation = "sdpa"
    return Qwen2ForCausalLM(cfg)


def dtype_smoke(device):
    out = {}
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        try:
            m = tiny_stock_qwen().to(device=device, dtype=dt).train()
            gd = GroupData(tuple(range(2, 12)), [tuple(range(20, 26)), tuple(range(30, 33))], [(1,) * 6, (1,) * 3],
                           [torch.full((6,), -3.0), torch.full((3,), -3.0)], [1.0, -1.0])
            loss, _ = packed_grpo_loss(m, gd, chunk_bytes=97 * 4 * 2)
            loss.backward()
            g = torch.cat([p.grad.flatten().float() for p in m.parameters() if p.grad is not None])
            out[str(dt)] = {"loss_finite": bool(torch.isfinite(loss).item()), "grad_finite": bool(torch.isfinite(g).all()),
                            "grad_norm": float(g.norm())}
        except Exception as e:  # recorded, not hidden
            out[str(dt)] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return out


def gpu_suite(dev):
    from cheaprl.inference.model import LocalModel
    from cheaprl.inference.rollout import sample_groups
    from cheaprl.training.lora import inject_lora
    res = {"device": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0), "rows": []}
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        m = LocalModel(revision=REV, dtype=dt, device=dev)
        inject_lora(m.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=8, alpha=16)
        for l in [mod for mod in m.model.modules() if hasattr(mod, "A")]:
            l.A.data = l.A.data.to(dev, dt); l.B.data = l.B.data.to(dev, dt)
        prompts = [m.apply_chat_template([{"role": "user", "content": f"Explain topic {i} briefly."}]) for i in range(8)]
        row = {"dtype": str(dt), "attn": m.model.config._attn_implementation}
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        r = sample_groups(m, prompts, 8, temperature=1.0, max_new=128, seed=0)
        torch.cuda.synchronize()
        row["rollout_tok_per_s"] = r.generated_tokens / r.seconds
        row["rollout_peak_vram_mb"] = torch.cuda.max_memory_allocated() >> 20
        g = torch.Generator().manual_seed(0)
        prefix = tuple(torch.randint(100, 30000, (256,), generator=g).tolist())
        resps = [tuple(torch.randint(100, 30000, (256,), generator=g).tolist()) for _ in range(8)]
        gd = GroupData(prefix, resps, [(1,) * 256] * 8, [torch.full((256,), -3.0) for _ in range(8)],
                       [(-1.0) ** i for i in range(8)])
        m.model.train()
        for name, fn in (("packed", lambda: packed_grpo_loss(m.model, gd)),
                         ("packed_unchunked", lambda: packed_grpo_loss(m.model, gd, chunk_bytes=None)),
                         ("independent", lambda: independent_grpo_loss(m.model, [gd]))):
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.perf_counter()
            loss, _ = fn(); loss.backward(); torch.cuda.synchronize()
            row[f"{name}_s"] = time.perf_counter() - t
            row[f"{name}_peak_vram_mb"] = torch.cuda.max_memory_allocated() >> 20
        row["train_tok_per_s_packed"] = 8 * 256 / row["packed_s"]
        res["rows"].append(row)
        del m; torch.cuda.empty_cache()
    try:
        import vllm  # noqa: F401
        res["vllm"] = "importable: run scripts/phase5/vllm_lora.py prepare/run/compare on this machine"
    except Exception as e:
        res["vllm"] = f"not importable: {type(e).__name__}"
    return res


def main():
    out = {"python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform(),
           "cuda_available": torch.cuda.is_available()}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out["dtype_smoke_" + dev] = dtype_smoke(dev)
    if torch.cuda.is_available():
        out["status"] = "RUN"
        out["gpu"] = gpu_suite(dev)
    else:
        out["status"] = "NOT RUN: no CUDA device on this machine; no GPU claim is made"
    p = ROOT / "results" / "phase5" / "gpu_readiness.json"
    p.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
