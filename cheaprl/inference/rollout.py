"""Batched GRPO rollouts on plain Transformers: many groups per forward, each prompt prefilled once.

    prompts (n, left-padded) --prefill once--> KV (n rows) --repeat_interleave(G)--> KV (n*G rows)
    then one batched decode step per token for ALL n*G branches; sampling and the behaviour log-prob of the
    chosen token are vectorised (no per-branch Python work in the inner loop).

Why this design (Phase 5, ROLLOUT_OPTIMIZATION.md): CPU decoding of a 0.5B model is bound by reading the weights,
so one forward of 16 rows costs little more than one of 4. Decoding several groups together is the measured lever;
the Phase 4 per-group SegmentedCache loop decoded one group at a time. The prompt KV is copied G times here (HF
DynamicCache), which costs P * n * G * ~24.6 KB fp32 for Qwen2.5-0.5B -- small next to the 2 GB of weights at
GRPO prompt lengths.

Behaviour log-probs are log_softmax(logits / T) of the sampled token: the distribution actually sampled from, so
the first-step importance ratio is 1 up to the numerical difference between decode and packed-training kernels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch


@dataclass
class Rollout:
    tokens: list[list[int]]          # n*G responses, grouped: prompt i owns rows i*G .. i*G+G-1; EOS kept
    logprobs: list[list[float]]      # behaviour log-prob of each response token
    seconds: float
    generated_tokens: int
    decode_steps: int
    stats: dict = field(default_factory=dict)


@torch.no_grad()
def sample_groups(model, prompts: list[list[int]], G: int, *, temperature: float, max_new: int, seed: int,
                  eos_ids: tuple[int, ...] | None = None, compact: float = 0.25) -> Rollout:
    """G samples for each prompt in ONE batched decode. temperature <= 0 is greedy.

    compact: finished rows are dropped from the batch (KV rows selected away) once they make up at least this
    fraction of the rows still being decoded; 0 disables. Uses only what has already been generated (no
    future-length information). Sampling is per-row identical either way only for greedy; with sampling the
    random stream is consumed by the active rows, so compact on/off draw different (equally valid) samples."""
    hf, tok = model.model, model.tokenizer
    dev = next(hf.parameters()).device
    eos = torch.tensor(eos_ids if eos_ids is not None else (tok.eos_token_id,), device=dev)
    pad = tok.pad_token_id if tok.pad_token_id is not None else int(eos[0])
    t0 = time.perf_counter()
    n, Lmax = len(prompts), max(len(p) for p in prompts)
    ids = torch.full((n, Lmax), pad, dtype=torch.long, device=dev)
    attn = torch.zeros((n, Lmax), dtype=torch.long, device=dev)
    for i, p in enumerate(prompts):
        ids[i, Lmax - len(p):] = torch.tensor(p, device=dev)
        attn[i, Lmax - len(p):] = 1
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    # logits_to_keep=1: only the last position's logits (full prefill logits would be n*L*V*4 bytes, ~630 MB at n=8)
    out = hf(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    if G > 1:
        cache.batch_repeat_interleave(G)
    B = n * G
    attn = attn.repeat_interleave(G, 0)
    nxt_pos = pos[:, -1].repeat_interleave(G) + 1
    logits = out.logits[:, -1].repeat_interleave(G, 0)
    gen = torch.Generator(device=dev).manual_seed(seed)
    toks = torch.full((B, max_new), pad, dtype=torch.long, device=dev)
    lps = torch.zeros((B, max_new), dtype=torch.float32, device=dev)
    ent = torch.zeros((B, max_new), dtype=torch.float32, device=dev)  # entropy of the sampling distribution at each step
    length = torch.full((B,), max_new, dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    rows = torch.arange(B, device=dev)   # batch row -> response index (changes only when finished rows are compacted away)
    T = temperature if temperature > 0 else 1.0
    steps, slots, compactions = 0, 0, 0
    for step in range(max_new):
        logp = torch.log_softmax(logits.float() / T, -1)
        if temperature > 0:
            t = torch.multinomial(logp.exp(), 1, generator=gen).squeeze(1)
        else:
            t = logits.argmax(-1)
        live = ~done[rows]
        t = torch.where(live, t, torch.full_like(t, pad))
        toks[rows, step] = t
        lps[rows, step] = logp.gather(-1, t.unsqueeze(1)).squeeze(1)
        ent[rows, step] = -(logp.exp() * logp).sum(-1)
        hit = live & torch.isin(t, eos)
        length[rows[hit]] = step + 1
        done[rows[hit]] = True
        steps, slots = step + 1, slots + len(rows)
        if bool(done.all()) or step == max_new - 1:
            break
        keep = ~done[rows]
        if compact and int((~keep).sum()) >= compact * len(rows):
            idx = keep.nonzero().squeeze(1)
            cache.batch_select_indices(idx)
            rows, attn, nxt_pos, t = rows[idx], attn[idx], nxt_pos[idx], t[idx]
            compactions += 1
        attn = torch.cat([attn, attn.new_ones((len(rows), 1))], 1)
        o = hf(input_ids=t.unsqueeze(1), attention_mask=attn, position_ids=nxt_pos.unsqueeze(1),
               past_key_values=cache, use_cache=True)
        nxt_pos = nxt_pos + 1
        logits = o.logits[:, -1]
    L = length.tolist()
    tokens = [toks[b, :L[b]].tolist() for b in range(B)]
    logprobs = [lps[b, :L[b]].tolist() for b in range(B)]
    valid = torch.arange(max_new, device=dev).unsqueeze(0) < length.unsqueeze(1)
    return Rollout(tokens, logprobs, time.perf_counter() - t0, sum(L), steps,
                   {"rows": B, "prompt_rows": n, "padded_prompt_len": Lmax, "decode_slots": slots,
                    "wasted_decode_slots": slots - sum(L), "compactions": compactions,
                    "mean_entropy": float((ent * valid).sum() / valid.sum().clamp(min=1)),
                    "eos_rate": float(done.float().mean())})
