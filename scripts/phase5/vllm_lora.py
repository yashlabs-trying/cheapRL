"""Phase 5.3: can vLLM serve the *current* policy (base + cheapRL LoRA), and what does each policy sync cost?

  prepare (Windows, HF):  build K adapters = K successive "policy versions" (LoRA B perturbed per version, so each
                          version is a different policy), export each in PEFT format, and record HF+LoRA reference
                          greedy tokens and per-token logprobs for fixed prompts under every version.
  run     (WSL, vLLM):    one engine with enable_lora; for each version load the adapter under a NEW lora id (the
                          per-step sync), generate greedy with logprobs, time the sync (first request on the new id
                          minus a warm request on the same id) and throughput with/without the adapter.
  compare (any):          vLLM vs HF tokens and logprobs per version; a stale-weights check (version k served with
                          version k-1's adapter must NOT match).
Raw: results/phase5/vllm_lora/{reference.json, vllm.json, compare.json}
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "phase5" / "vllm_lora"
REV = "7ae557604adf67be50417f59c2c2f167def9a775"
VERSIONS, MAX_NEW, RANK, ALPHA = 3, 32, 8, 16
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
QUESTIONS = ["Write a Python function that reverses a string.", "What is 17 * 23? Answer with the number.",
             "Name three prime numbers.", "Fix the SQL: SELECT * FORM users;"]


def prepare():
    import torch
    from safetensors.torch import save_file
    sys.path.insert(0, str(ROOT))
    from cheaprl.inference.model import LocalModel
    from cheaprl.inference.rollout import sample_groups
    from cheaprl.training.lora import LoRALinear, inject_lora
    from cheaprl.training.grpo import pack_shared, packed_logprobs
    torch.set_num_threads(4)
    m = LocalModel(revision=REV)
    inject_lora(m.model, targets=TARGETS, rank=RANK, alpha=ALPHA)
    named = [(n, mod) for n, mod in m.model.named_modules() if isinstance(mod, LoRALinear)]
    prompts = [m.apply_chat_template([{"role": "user", "content": q}]) for q in QUESTIONS]
    ref = {"prompts": prompts, "versions": []}
    g = torch.Generator().manual_seed(0)
    for v in range(VERSIONS):
        with torch.no_grad():  # a new policy version: a step-sized change to every adapter
            for _, mod in named:
                mod.B.add_(torch.randn(mod.B.shape, generator=g) * 2e-3)
        d = OUT / f"adapter_v{v}"
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        tensors = {}
        for n, mod in named:  # PEFT key layout for Qwen2: base_model.model.<module path>.lora_{A,B}.weight
            tensors[f"base_model.model.{n}.lora_A.weight"] = mod.A.detach().contiguous()
            tensors[f"base_model.model.{n}.lora_B.weight"] = mod.B.detach().contiguous()
        save_file(tensors, str(d / "adapter_model.safetensors"))
        (d / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": RANK, "lora_alpha": ALPHA, "lora_dropout": 0.0,
            "target_modules": list(TARGETS), "bias": "none", "fan_in_fan_out": False, "use_rslora": False,
            "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct"}))
        export_s = time.perf_counter() - t0
        r = sample_groups(m, prompts, 1, temperature=0.0, max_new=MAX_NEW, seed=0)
        lps = []
        with torch.no_grad():
            for p, t in zip(prompts, r.tokens):
                lps.append(packed_logprobs(m.model, pack_shared(p, [t]), temperature=1.0)[0].tolist())
        ref["versions"].append({"version": v, "tokens": r.tokens, "logprobs": lps, "export_s": export_s,
                                "adapter_bytes": (d / "adapter_model.safetensors").stat().st_size})
        print("prepared version", v, f"export {export_s:.3f}s", flush=True)
    (OUT / "reference.json").write_text(json.dumps(ref))


def run():
    os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "2")
    os.environ.setdefault("VLLM_CPU_OMP_THREADS_BIND", "0-3")
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    ref = json.loads((OUT / "reference.json").read_text())
    prompts = [TokensPrompt(prompt_token_ids=p) for p in ref["prompts"]]
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW, logprobs=0)
    res = {"vllm": vllm.__version__, "versions": []}
    t0 = time.perf_counter()
    llm = LLM("Qwen/Qwen2.5-0.5B-Instruct", revision=REV, dtype="float32", enable_lora=True, max_lora_rank=RANK,
              max_loras=1, max_model_len=2048, seed=0, enforce_eager=True, enable_prefix_caching=False)
    res["engine_init_s"] = time.perf_counter() - t0

    def gen(lora=None):
        t = time.perf_counter()
        outs = llm.generate(prompts, sp, lora_request=lora, use_tqdm=False)
        dt = time.perf_counter() - t
        toks = [list(o.outputs[0].token_ids) for o in outs]
        # with logprobs=0 vLLM returns, per step, a dict that contains the sampled token's logprob
        lps =[[float(d[t].logprob) for d, t in zip(o.outputs[0].logprobs, o.outputs[0].token_ids)] for o in outs]
        return dt, toks, lps

    gen(); res["base_warm_s"] = gen()[0]
    for v in range(VERSIONS):
        path = str(OUT / f"adapter_v{v}")
        req = LoRARequest(f"policy_v{v}", v + 1, path)  # a new id per policy version = one sync
        first_s, toks, lps = gen(req)
        warm_s = gen(req)[0]
        stale = gen(LoRARequest(f"policy_v{v - 1}", v, str(OUT / f"adapter_v{v - 1}")))[1] if v else None
        res["versions"].append({"version": v, "first_request_s": first_s, "warm_request_s": warm_s,
                                "sync_overhead_s": first_s - warm_s, "tokens": toks, "logprobs": lps,
                                "stale_tokens": stale})
        print(json.dumps({"version": v, "first": round(first_s, 3), "warm": round(warm_s, 3)}), flush=True)
    res["generated_tokens_per_request"] = sum(len(t) for t in res["versions"][-1]["tokens"])
    (OUT / "vllm.json").write_text(json.dumps(res))


def compare():
    ref = json.loads((OUT / "reference.json").read_text())
    got = json.loads((OUT / "vllm.json").read_text())
    rows = []
    for rv, gv in zip(ref["versions"], got["versions"]):
        same = [a == b for a, b in zip(rv["tokens"], gv["tokens"])]
        drift = []
        for a, b, ta, tb in zip(rv["logprobs"], gv["logprobs"], rv["tokens"], gv["tokens"]):
            n = 0
            while n < min(len(ta), len(tb)) and ta[n] == tb[n]:
                n += 1
            drift += [abs(x - y) for x, y in zip(a[:n], b[:n])]
        stale_same = None if gv["stale_tokens"] is None else [a == b for a, b in zip(rv["tokens"], gv["stale_tokens"])]
        rows.append({"version": rv["version"], "token_identical": same, "max_abs_logprob_diff": max(drift) if drift else None,
                     "mean_abs_logprob_diff": sum(drift) / len(drift) if drift else None,
                     "stale_adapter_token_identical": stale_same, "export_s": rv["export_s"],
                     "sync_overhead_s": gv["sync_overhead_s"], "first_request_s": gv["first_request_s"],
                     "warm_request_s": gv["warm_request_s"], "adapter_bytes": rv["adapter_bytes"]})
    out = {"engine_init_s": got["engine_init_s"], "base_warm_s": got["base_warm_s"], "vllm": got["vllm"], "rows": rows}
    (OUT / "compare.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"prepare": prepare, "run": run, "compare": compare}[sys.argv[1]]()
