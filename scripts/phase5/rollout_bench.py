"""Rollout A/B: Phase 4 per-group SegmentedCache loop (A, copied verbatim from 165c9b9 agent_rl.sample_group, only the
EOS set made a parameter) vs Phase 5 batched Transformers rollout (B, cheaprl.inference.rollout.sample_groups).

Checks: (1) B greedy == unbatched greedy reference token-for-token (left padding, G copies); (2) behaviour log-probs
of sampled tokens vs a teacher-forced recompute with the training path (packed forward) for A and B;
(3) timing on real train prompts: fixed-length decode (EOS ignored: identical work for A and B) and EOS-terminated.
Usage: python scripts/phase5/rollout_bench.py [--quick]. Raw: results/phase5/rollout_bench.json"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import psutil, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "qualification"))
import _phase4_segkv as segkv  # noqa: E402  (historical Phase 4 baseline, script-local)
from _phase4_segkv import cache_blocks  # noqa: E402
from cheaprl.inference.model import LocalModel  # noqa: E402
from cheaprl.inference.rollout import sample_groups  # noqa: E402
from cheaprl.training.grpo import pack_shared, packed_logprobs  # noqa: E402
import train_tasks  # noqa: E402
from eval_tasks import SYSTEM, REV  # noqa: E402

OUT = ROOT / "results" / "phase5" / "rollout_bench.json"


def _pick(logits, temperature, gen):
    if temperature <= 0:
        return int(torch.argmax(logits))
    probs = torch.softmax(logits.double() / temperature, -1)
    return int(torch.multinomial(probs, 1, generator=gen))


@torch.no_grad()
def phase4_sample_group(model, prompt, G, *, temperature, max_new, seed, eos_ids):
    """165c9b9 agent_rl.sample_group(shared=True), verbatim except `eos` -> `eos_ids` set."""
    hf = model.model
    gens = [torch.Generator().manual_seed(seed * 1000 + i) for i in range(G)]
    T = max(temperature, 1e-6)
    t0 = time.perf_counter()
    toks = [[] for _ in range(G)]; lps = [[] for _ in range(G)]
    out = hf(input_ids=torch.tensor([prompt]), use_cache=True)
    last = out.logits[0, -1].double()
    blocks = cache_blocks(out.past_key_values)
    done = [False] * G; cur = []
    for i in range(G):
        t = _pick(last, temperature, gens[i])
        toks[i].append(t); lps[i].append(float(torch.log_softmax(last / T, -1)[t]))
        done[i] = t in eos_ids; cur.append(t)
    prev = hf.config._attn_implementation
    segkv.register(); hf.set_attn_implementation(segkv.ATTN_NAME)
    try:
        cache = segkv.SegmentedCache(blocks, G, max_new + 1)
        P = len(prompt)
        for step in range(1, max_new):
            if all(done):
                break
            o = hf(input_ids=torch.tensor(cur).view(G, 1), position_ids=torch.full((G, 1), P + step - 1),
                   past_key_values=cache, attention_mask={"full_attention": None}, use_cache=True)
            lg = o.logits[:, -1].double(); logp = torch.log_softmax(lg / T, -1)
            for i in range(G):
                if done[i]:
                    cur[i] = list(eos_ids)[0] if eos_ids else 0; continue
                t = _pick(lg[i], temperature, gens[i])
                toks[i].append(t); lps[i].append(float(logp[i, t])); done[i] = t in eos_ids; cur[i] = t
    finally:
        hf.set_attn_implementation(prev)
    return toks, lps, time.perf_counter() - t0


def run_A(model, prompts, G, temp, max_new, seed, eos_ids):
    t0 = time.perf_counter(); toks, lps = [], []
    for j, p in enumerate(prompts):
        a, b, _ = phase4_sample_group(model, p, G, temperature=temp, max_new=max_new, seed=seed + j, eos_ids=eos_ids)
        toks += a; lps += b
    return toks, lps, time.perf_counter() - t0


def run_B(model, prompts, G, temp, max_new, seed, eos_ids):
    r = sample_groups(model, prompts, G, temperature=temp, max_new=max_new, seed=seed, eos_ids=eos_ids)
    return r.tokens, r.logprobs, r.seconds


@torch.no_grad()
def lp_drift(model, prompts, G, toks, lps, temp):
    worst, n = 0.0, 0
    for j, p in enumerate(prompts):
        rows = toks[j * G:(j + 1) * G]; olds = lps[j * G:(j + 1) * G]
        keep = [i for i, r in enumerate(rows) if r]
        b = pack_shared(p, [rows[i] for i in keep])
        new = packed_logprobs(model.model, b, temperature=temp)
        for i, lp in zip(keep, new):
            worst = max(worst, float((lp - torch.tensor(olds[i])).abs().max())); n += len(rows[i])
    return worst, n


def main():
    quick = "--quick" in sys.argv
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    model = LocalModel(revision=REV)
    tok = model.tokenizer
    eos = (tok.eos_token_id,)
    tasks = train_tasks.build("train")
    P = [model.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["prompt"]}])
         for t in tasks[:16]]
    proc = psutil.Process()
    R = json.loads(OUT.read_text()) if OUT.exists() else {}
    R["env"] = {"torch": torch.__version__, "threads": torch.get_num_threads(), "prompt_lens": [len(p) for p in P[:8]]}

    # (1) correctness: B greedy vs unbatched reference greedy (HF, one sequence at a time)
    if "greedy_equivalence" not in R:
        ref = []
        for p in P[:4]:
            out = model.model.generate(input_ids=torch.tensor([p]), attention_mask=torch.ones(1, len(p), dtype=torch.long),
                                       max_new_tokens=48, do_sample=False, repetition_penalty=1.0, top_k=None, top_p=None,
                                       temperature=None, eos_token_id=list(eos), pad_token_id=eos[0])  # RAW greedy: the model generation_config would add repetition_penalty=1.1
            s = out[0, len(p):].tolist(); ref.append(s[:s.index(eos[0]) + 1] if eos[0] in s else s)
        rb = sample_groups(model, P[:4], 3, temperature=0.0, max_new=48, seed=0, eos_ids=eos)
        agree = all(rb.tokens[j * 3 + g] == ref[j] for j in range(4) for g in range(3))
        R["greedy_equivalence"] = {"prompts": 4, "copies": 3, "token_identical": agree,
                                   "lens_ref": [len(x) for x in ref], "lens_B": [len(x) for x in rb.tokens]}
        print("greedy", R["greedy_equivalence"], flush=True); OUT.write_text(json.dumps(R, indent=1))

    # (2) behaviour log-prob vs training recompute
    if "logprob_drift" not in R:
        R["logprob_drift"] = {}
        for name, fn in (("A", run_A), ("B", run_B)):
            t, l, _ = fn(model, P[:2], 4, 1.0, 32, 7, eos)
            w, n = lp_drift(model, P[:2], 4, t, l, 1.0)
            R["logprob_drift"][name] = {"max_abs": w, "tokens": n}
        print("drift", R["logprob_drift"], flush=True); OUT.write_text(json.dumps(R, indent=1))

    # (3) timing
    cfgs = [(1, 4, 128), (4, 4, 128), (8, 4, 64), (2, 8, 64)] if not quick else [(1, 4, 32), (4, 4, 32)]
    reps = 3 if not quick else 1
    R.setdefault("timing", {})
    for (n, G, S) in cfgs:
        for mode, eos_ids in (("fixed", ()), ("eos", eos)):
            key = f"n{n}_G{G}_S{S}_{mode}"
            if key in R["timing"]:
                continue
            row = {}
            for name, fn in (("A", run_A), ("B", run_B)):
                ts, gen = [], []
                for r in range(reps):
                    rss0 = proc.memory_info().rss
                    toks, _, sec = fn(model, P[:n], G, 1.0, S, 100 + r, eos_ids)
                    ts.append(sec); gen.append(sum(len(t) for t in toks))
                row[name] = {"seconds": ts, "median_s": sorted(ts)[len(ts) // 2], "generated": gen,
                             "tok_per_s_median": sorted(g / s for g, s in zip(gen, ts))[len(ts) // 2],
                             "rss_after_mb": proc.memory_info().rss >> 20,
                             "avail_mb": psutil.virtual_memory().available >> 20}
            row["speedup_tok_per_s"] = row["B"]["tok_per_s_median"] / row["A"]["tok_per_s_median"]
            R["timing"][key] = row
            print(key, {k: (v["median_s"], round(v["tok_per_s_median"], 2)) if isinstance(v, dict) else round(v, 2) for k, v in row.items()}, flush=True)
            OUT.write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
