"""Scheduling comparison (Phase 4, section 11) on a fixed 32-request mixed-length workload, all arriving at t=0.
Strategies on HF transformers (fp32, 4 threads, greedy, EOS ignored via min_new_tokens):
  fcfs_sequential  : one request at a time, arrival order
  fcfs_static_b8   : arrival-order batches of 8 (left padding; each batch decodes to its longest request)
  length_aware_b8  : batches of 8 after sorting by (max_tokens, prompt_len) - fewer wasted decode steps
vLLM continuous batching on the identical workload is measured by vllm_qual.py (WSL).
cheapRL has no scheduler (removed in Phase 3 after measurement); its rollout path is group-shared decoding.
Raw: results/qualification/sched_qual.json
"""
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
REV = "7ae557604adf67be50417f59c2c2f167def9a775"


def workload():
    g = torch.Generator().manual_seed(5)
    reqs = [(int(torch.randint(16, 512, (1,), generator=g)), int(torch.randint(8, 128, (1,), generator=g))) for _ in range(32)]
    prompts = [torch.randint(1000, 30000, (p,), generator=g).tolist() for p, _ in reqs]
    return reqs, prompts


def main():
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM
    path = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision=REV, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    reqs, prompts = workload()
    pad = 151643

    @torch.no_grad()
    def run_batch(idx):
        L = max(len(prompts[i]) for i in idx)
        ids = torch.tensor([[pad] * (L - len(prompts[i])) + prompts[i] for i in idx])
        am = torch.tensor([[0] * (L - len(prompts[i])) + [1] * len(prompts[i]) for i in idx])
        m = max(reqs[i][1] for i in idx)
        model.generate(input_ids=ids, attention_mask=am, max_new_tokens=m, min_new_tokens=m, do_sample=False,
                       pad_token_id=pad)
        return m * len(idx)

    res = {"workload": reqs, "gen_tokens_needed": sum(s for _, s in reqs)}
    order_fcfs = list(range(len(reqs)))
    order_len = sorted(order_fcfs, key=lambda i: (reqs[i][1], reqs[i][0]))
    plans = {"fcfs_sequential": [[i] for i in order_fcfs],
             "fcfs_static_b8": [order_fcfs[i:i + 8] for i in range(0, 32, 8)],
             "length_aware_b8": [order_len[i:i + 8] for i in range(0, 32, 8)]}
    run_batch([0])  # warm-up
    for name, batches in plans.items():
        t0 = time.perf_counter()
        done = {}
        computed = 0
        for b in batches:
            computed += run_batch(b)
            t = time.perf_counter() - t0
            for i in b:
                done[i] = t
        wall = time.perf_counter() - t0
        lat = sorted(done.values())
        res[name] = {"wall_s": wall, "useful_tok_per_s": res["gen_tokens_needed"] / wall,
                     "decode_slots_computed": computed, "waste_frac": 1 - res["gen_tokens_needed"] / computed,
                     "p50_latency_s": lat[len(lat) // 2], "p95_latency_s": lat[int(0.95 * (len(lat) - 1))]}
        print(name, json.dumps(res[name]), flush=True)
    (ROOT / "results" / "qualification" / "sched_qual.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
