"""vLLM CPU backend (WSL2) qualification: prefix caching on/off on the shared-prefix workload used by kv_qual.py,
plus a mixed-length continuous-batching throughput run for the scheduling comparison.
Run inside WSL:  ~/vllm-qual/.venv/bin/python /mnt/c/.../scripts/qualification/vllm_qual.py <out.json> [dtype]
Prompts are token ids generated exactly as in kv_qual.py (seeded torch.randint), greedy decoding, ignore_eos.
"""
import json
import os
import sys
import time

os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "2")
os.environ.setdefault("VLLM_CPU_OMP_THREADS_BIND", "0-3")

import torch  # noqa: E402

REV = "7ae557604adf67be50417f59c2c2f167def9a775"
CONFIGS = [(4, 512, 32), (8, 512, 32), (16, 512, 32), (32, 512, 32), (8, 128, 32), (8, 2048, 32), (8, 512, 8), (2, 32, 128)]


def workload(N, P):
    g = torch.Generator().manual_seed(1000 + P)
    prefix = torch.randint(1000, 30000, (1, P), generator=g)[0].tolist()
    first = torch.randint(1000, 30000, (N,), generator=g).tolist()
    return [prefix + [f] for f in first]


def main():
    out_path, dtype = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "float32")
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    res = {"dtype": dtype, "env": {k: os.environ[k] for k in ("VLLM_CPU_KVCACHE_SPACE", "VLLM_CPU_OMP_THREADS_BIND")},
           "rows": [], "versions": {"torch": torch.__version__}}
    import vllm
    res["versions"]["vllm"] = vllm.__version__
    for prefix_caching in (True, False):
        t0 = time.perf_counter()
        llm = LLM("Qwen/Qwen2.5-0.5B-Instruct", revision=REV, dtype=dtype, enable_prefix_caching=prefix_caching,
                  max_model_len=4096, seed=0, enforce_eager=True)
        load_s = time.perf_counter() - t0
        for N, P, S in CONFIGS:
            prompts = [TokensPrompt(prompt_token_ids=p) for p in workload(N, P)]
            sp = SamplingParams(temperature=0.0, max_tokens=S + 1, ignore_eos=True)
            runs = []
            for rep in range(3):
                if prefix_caching:
                    llm.reset_prefix_cache()  # cold within each repeat: the shared prefix is reused only inside the batch
                t = time.perf_counter()
                outs = llm.generate(prompts, sp, use_tqdm=False)
                runs.append(time.perf_counter() - t)
            toks = [[p["prompt_token_ids"][-1]] + list(o.outputs[0].token_ids)[:S] for p, o in zip(prompts, outs)]
            ttft = [o.metrics.first_token_latency if getattr(o, "metrics", None) and hasattr(o.metrics, "first_token_latency") else None for o in outs]
            row = {"N": N, "P": P, "S": S, "prefix_caching": prefix_caching, "cold_s": runs[0],
                   "warm_median_s": sorted(runs[1:])[len(runs[1:]) // 2], "all_s": runs,
                   "decode_tok_per_s_end_to_end": N * S / sorted(runs[1:])[len(runs[1:]) // 2], "tokens": toks,
                   "ttft_s": ttft[:2]}
            res["rows"].append(row)
            print(json.dumps({k: row[k] for k in ("N", "P", "S", "prefix_caching", "warm_median_s")}), flush=True)
        if prefix_caching:  # continuous batching / scheduling workload: 32 requests, mixed lengths (same generator as sched_qual.py)
            g = torch.Generator().manual_seed(5)
            reqs = [(int(torch.randint(16, 512, (1,), generator=g)), int(torch.randint(8, 128, (1,), generator=g))) for _ in range(32)]
            prompts = [TokensPrompt(prompt_token_ids=torch.randint(1000, 30000, (p,), generator=g).tolist()) for p, _ in reqs]
            sps = [SamplingParams(temperature=0.0, max_tokens=s, ignore_eos=True) for _, s in reqs]
            t = time.perf_counter()
            outs = llm.generate(prompts, sps, use_tqdm=False)
            wall = time.perf_counter() - t
            res["continuous_batching"] = {"requests": len(reqs), "gen_tokens": sum(s for _, s in reqs),
                                          "prompt_tokens": sum(p for p, _ in reqs), "wall_s": wall,
                                          "gen_tok_per_s": sum(s for _, s in reqs) / wall, "workload": reqs}
            print("continuous batching", res["continuous_batching"]["gen_tok_per_s"], flush=True)
        res.setdefault("load_s", {})[str(prefix_caching)] = load_s
        del llm
        import gc
        gc.collect()
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
