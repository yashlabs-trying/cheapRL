"""Real-model agent RL on executable tasks (GRPO / SFT / rejection-sampling SFT).

Pieces (each small, each measured):
  * `sample_group`  : G samples from one prompt. The prompt is prefilled once;
                      the G branches decode together over a SegmentedCache
                      (shared prefix stored once) or, for the reference
                      condition, each sample re-runs the full prompt.
                      Per-branch RNG streams make both paths draw identical
                      samples. Logprobs are logged under the SAMPLING
                      temperature (behavior policy).
  * `Verifier`      : executes the answer (subprocess). Results are memoized
                      by (task id, exact answer text) -- sound because the
                      verifier is deterministic and the key is its full input.
  * `train_step`    : one optimizer step over a batch of groups with the
                      temperature-consistent clipped objective (grpo_hf).
"""

from __future__ import annotations

import math
import random
import re
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

from ..benchmarks import agent_tasks as at
from ..inference import segkv
from ..inference.kv import cache_blocks
from .grpo_hf import GroupData, group_advantages, independent_grpo_loss, packed_grpo_loss

SYSTEM = "You are a careful software engineering agent. Follow the answer format exactly."
MAX_NEW = {"deps": 24, "config": 14, "repair": 3, "repair_ood": 3}


def answer_text(family: str, text: str) -> str:
    text = text.strip()
    return text.splitlines()[0].strip() if text else ""


@dataclass
class Episode:
    task: at.AgentTask
    prompt_ids: list[int]
    step: int = 0                     # repair: 0 first attempt, 1 corrective attempt
    tried: list[str] = field(default_factory=list)


class Verifier:
    def __init__(self):
        self.memo: dict[tuple[str, str, int], dict] = {}
        self.calls = 0
        self.hits = 0
        self.seconds = 0.0
        self.obs_memo: dict[str, str] = {}

    def __call__(self, task: at.AgentTask, answer: str) -> dict:
        key = (task.id, answer, 0)
        if key in self.memo:
            self.hits += 1
            return self.memo[key]
        t0 = time.perf_counter()
        r = at.verify(task, answer)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        self.memo[key] = r
        return r

    def observation(self, task: at.AgentTask) -> str:
        base = task.id.split("@")[0]  # option rotations share the same failing program
        if base not in self.obs_memo:
            t0 = time.perf_counter()
            self.obs_memo[base] = at.repair_observation(task)[1]
            self.seconds += time.perf_counter() - t0
            self.calls += 1
        return self.obs_memo[base]


def episode_prompt(model, verifier: Verifier, task: at.AgentTask, *, tried=None, last_obs=None) -> list[int]:
    if task.family in ("repair", "repair_ood"):
        user = at.repair_prompt(task, verifier.observation(task), tried, last_obs)
    else:
        user = task.prompt
    return model.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])


# ---------------------------------------------------------------- sampling
def _pick(logits: torch.Tensor, temperature: float, gen: Optional[torch.Generator]) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits))
    probs = torch.softmax(logits.double() / temperature, -1)
    return int(torch.multinomial(probs, 1, generator=gen))


@torch.no_grad()
def sample_group(model, prompt: list[int], G: int, *, temperature: float, max_new: int, seed: int,
                 shared: bool = True) -> tuple[list[list[int]], list[list[float]], dict]:
    """Returns (responses, behavior logprobs, cost). Responses end at EOS (kept)."""
    hf = model.model
    eos = model.tokenizer.eos_token_id
    gens = [torch.Generator().manual_seed(seed * 1000 + i) for i in range(G)]
    T = max(temperature, 1e-6)
    t0 = time.perf_counter()
    toks: list[list[int]] = [[] for _ in range(G)]
    lps: list[list[float]] = [[] for _ in range(G)]
    computed = 0
    if shared:
        out = hf(input_ids=torch.tensor([prompt]), use_cache=True)
        computed += len(prompt)
        last = out.logits[0, -1].double()
        blocks = cache_blocks(out.past_key_values)
        done = [False] * G
        cur = []
        for i in range(G):
            t = _pick(last, temperature, gens[i])
            toks[i].append(t); lps[i].append(float(torch.log_softmax(last / T, -1)[t]))
            done[i] = t == eos
            cur.append(t)
        prev = hf.config._attn_implementation
        segkv.register()
        hf.set_attn_implementation(segkv.ATTN_NAME)
        try:
            cache = segkv.SegmentedCache(blocks, G, max_new + 1)
            P = len(prompt)
            for step in range(1, max_new):
                if all(done):
                    break
                o = hf(input_ids=torch.tensor(cur).view(G, 1), position_ids=torch.full((G, 1), P + step - 1),
                       past_key_values=cache, attention_mask={"full_attention": None}, use_cache=True)
                computed += G
                lg = o.logits[:, -1].double()
                logp = torch.log_softmax(lg / T, -1)
                for i in range(G):
                    if done[i]:
                        cur[i] = eos
                        continue
                    t = _pick(lg[i], temperature, gens[i])
                    toks[i].append(t); lps[i].append(float(logp[i, t]))
                    done[i] = t == eos
                    cur[i] = t
        finally:
            hf.set_attn_implementation(prev)
    else:
        for i in range(G):
            out = hf(input_ids=torch.tensor([prompt]), use_cache=True)
            computed += len(prompt)
            lg, past = out.logits[0, -1].double(), out.past_key_values
            for step in range(max_new):
                t = _pick(lg, temperature, gens[i])
                toks[i].append(t); lps[i].append(float(torch.log_softmax(lg / T, -1)[t]))
                if t == eos or step == max_new - 1:
                    break
                o = hf(input_ids=torch.tensor([[t]]), past_key_values=past, use_cache=True)
                computed += 1
                lg, past = o.logits[0, -1].double(), o.past_key_values
    return toks, lps, {"seconds": time.perf_counter() - t0, "computed_tokens": computed,
                       "generated_tokens": sum(len(t) for t in toks)}


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def _episode(model, verifier: Verifier, task: at.AgentTask, attempts: int) -> tuple[dict, int]:
    prompt = episode_prompt(model, verifier, task)
    toks, _lps, c = sample_group(model, prompt, 1, temperature=0.0, max_new=MAX_NEW[task.family], seed=0)
    gen = c["generated_tokens"]
    ans = answer_text(task.family, model.decode(toks[0]))
    r = verifier(task, ans)
    row = {"answer": ans[:60], "ok_first": r["ok"], "ok": r["ok"], "letter": r.get("letter")}
    if task.family in ("repair", "repair_ood") and not r["ok"] and attempts > 1 and r.get("letter"):
        prompt2 = episode_prompt(model, verifier, task, tried=[r["letter"]], last_obs=r["detail"])
        toks2, _, c2 = sample_group(model, prompt2, 1, temperature=0.0, max_new=MAX_NEW[task.family], seed=0)
        gen += c2["generated_tokens"]
        ans2 = answer_text(task.family, model.decode(toks2[0]))
        row.update({"answer2": ans2[:20], "ok": verifier(task, ans2)["ok"]})
    return row, gen


def evaluate(model, verifier: Verifier, tasks: list[at.AgentTask], *, attempts: int = 2) -> dict:
    """Greedy evaluation. Multiple-choice (repair) tasks are scored position-invariantly: the task is
    run under all 4 cyclic option rotations and counts as solved only if solved in every rotation
    (`ok`); `ok_rot_mean` is the per-rotation success rate. A constant-letter policy scores ok=0 and
    ok_rot_mean<=0.5 (<=0.25 first-attempt), whatever the answer key."""
    rows = []
    t0 = time.perf_counter()
    gen_tokens = 0
    for task in tasks:
        rots = range(4) if task.family in ("repair", "repair_ood") else range(1)
        subs = []
        for k in rots:
            sub, g = _episode(model, verifier, at.rotate_options(task, k), attempts)
            subs.append(sub); gen_tokens += g
        row = {"task": task.id, "family": task.family, "answer": subs[0]["answer"],
               "ok": all(x["ok"] for x in subs), "ok_first": all(x["ok_first"] for x in subs),
               "ok_rot_mean": sum(x["ok"] for x in subs) / len(subs),
               "letters": "".join(x["letter"] or "-" for x in subs) if len(subs) > 1 else None}
        rows.append(row)
    fam = {}
    for r in rows:
        f = fam.setdefault(r["family"], {"n": 0, "ok": 0, "ok_first": 0, "ok_rot_mean": 0.0})
        f["n"] += 1; f["ok"] += r["ok"]; f["ok_first"] += r["ok_first"]; f["ok_rot_mean"] += r["ok_rot_mean"]
    for f in fam.values():
        f["ok_rot_mean"] = round(f["ok_rot_mean"], 3)
    return {"n": len(rows), "ok": sum(r["ok"] for r in rows), "ok_first": sum(r["ok_first"] for r in rows),
            "by_family": fam, "rows": rows, "seconds": round(time.perf_counter() - t0, 2),
            "generated_tokens": gen_tokens}


# ---------------------------------------------------------------- training
@dataclass
class RecipeConfig:
    method: str = "grpo"            # grpo | sft | rft
    lr: float = 1e-5
    group_size: int = 8
    temperature: float = 1.0
    prompts_per_step: int = 8
    clip: float = 0.2
    clip_high: Optional[float] = None
    scale_by_std: bool = True
    kl_beta: float = 0.0
    grad_clip: float = 1.0
    dynamic_sampling: bool = False   # resample zero-variance groups within budget
    max_resample: int = 1
    shared_prefix: bool = True       # cheapRL shared-prefix rollouts + tree training
    train_mode: str = "auto"         # auto (dense unless mask > budget, then tree) | tree | dense | independent
    shaped_reward: bool = False


def reward_of(task: at.AgentTask, r: dict, text: str, shaped: bool) -> float:
    if not shaped:
        return 1.0 if r["ok"] else 0.0
    # potential-free shaping that cannot exceed the terminal reward: a well-formed
    # action earns 0.1 only when the task is still failed; success is always 1.0.
    if r["ok"]:
        return 1.0
    well_formed = {"deps": "," in text, "config": "=" in text,
                   "repair": r.get("letter") is not None, "repair_ood": r.get("letter") is not None}
    return 0.1 if well_formed[task.family] else 0.0


def oracle_answer(task: at.AgentTask) -> str:
    """Verified demonstration for SFT (checked by the verifier before use)."""
    if task.family == "deps":
        deps, order, done = task.data["deps"], [], set()
        while len(order) < len(deps):
            for m in sorted(deps):
                if m not in done and all(d in done for d in deps[m]):
                    order.append(m); done.add(m); break
        return ",".join(order)
    if task.family == "config":
        return f"{task.data['key']}={at._CFG_VALUES[task.data['key']]}"
    return task.correct


def lora_layers_version(layers) -> int:
    return getattr(layers, "_version", 0)
