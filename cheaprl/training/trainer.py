"""On-policy GRPO on executable tasks -- the one training path.

    batched rollout (inference.rollout) -> sandboxed verification (Verifier) -> group advantages
    -> packed shared-prompt loss (training.grpo) -> AdamW step -> policy_version += 1

Every knob is a TrainConfig field. Per-step diagnostics are returned by `Trainer.step` and are meant to be logged
at every optimizer step (reward mean/variance, useful groups, entropy, KL to the base policy, clip fraction, ratio
range, grad and update norms, valid-completion and EOS rates, tokens, lr, stage timings).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import torch

from ..inference.rollout import sample_groups
from .grpo import LOGIT_CHUNK_BYTES, GroupData, group_advantages, pack_shared, packed_grpo_loss, packed_logprobs
from .lora import set_lora_enabled


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    files: dict = field(default_factory=dict)   # verifier files; the model's answer is written to `answer_file`
    argv: tuple = ("python3", "-I", "test.py")  # verifier command (exit 0 = correct), run inside the sandbox
    answer_file: str = "answer.txt"
    family: str = ""


class Verifier:
    """Binary reward from the isolated executor (cheaprl.environments.sandbox).

    Identical (verifier, answer) pairs are executed once per process: the key is the sha256 of the verifier files,
    argv, answer text and sandbox limits, and the verifier is a deterministic program. Transient outcomes (timeout,
    signal) are never memoised; sandbox infrastructure errors propagate (never scored as wrong)."""

    TRANSIENT = (124, 137, -9)
    MAX_MEMO = 200_000  # bounded: cleared when full (entries are tiny; this caps a long run's memory)

    def __init__(self, sandbox):
        self.sandbox = sandbox
        self.memo: dict[str, float] = {}
        self.executed = self.reused = 0
        self.seconds = 0.0

    def _key(self, task: Task, answer: str) -> str:
        blob = json.dumps([task.files, list(task.argv), task.answer_file, answer, asdict(self.sandbox.limits)],
                          sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def __call__(self, tasks: list[Task], answers: list[str]) -> list[float]:
        answers = [a.encode("utf-8", "replace").decode("utf-8") for a in answers]  # lone surrogates -> '?'
        keys = [self._key(t, a) for t, a in zip(tasks, answers)]
        todo = {}
        for k, t, a in zip(keys, tasks, answers):
            if k not in self.memo and k not in todo:
                todo[k] = ({**t.files, t.answer_file: a}, list(t.argv))
        self.reused += len(keys) - len(todo)
        if todo:
            if len(self.memo) + len(todo) > self.MAX_MEMO:
                self.memo.clear()
            t0 = time.perf_counter()
            results = self.sandbox.run_many(list(todo.values()))
            self.seconds += time.perf_counter() - t0
            self.executed += len(todo)
            fresh = {}
            for k, r in zip(todo, results):
                fresh[k] = 1.0 if r["rc"] == 0 else 0.0
                if r["rc"] not in self.TRANSIENT:
                    self.memo[k] = fresh[k]
            return [self.memo.get(k, fresh.get(k, 0.0)) for k in keys]
        return [self.memo[k] for k in keys]


@dataclass
class TrainConfig:
    lr: float = 1e-5
    group_size: int = 4
    prompts_per_step: int = 4
    temperature: float = 1.0
    max_new: int = 128
    clip: float = 0.2
    clip_high: Optional[float] = None
    kl_beta: float = 0.0
    kl_every: int = 10           # KL-to-base monitor every k steps when kl_beta=0 (a full ref forward; 0 = off)
    grad_clip: float = 1.0
    sample_std: bool = False           # True: Bessel std (TRL/veRL); False: population std
    dynamic_sampling: bool = False     # redraw zero-variance groups (DAPO); the extra tokens are counted
    max_resample: int = 2
    logit_chunk_bytes: int = LOGIT_CHUNK_BYTES
    activation_checkpointing: bool = False
    seed: int = 0


def chat_prompt(model, system: str, user: str) -> list[int]:
    return model.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}])


class Trainer:
    def __init__(self, model, lora_layers, cfg: TrainConfig, verifier: Verifier, *, system: str):
        self.model, self.layers, self.cfg, self.verifier, self.system = model, lora_layers, cfg, verifier, system
        self.params = [p for l in lora_layers for p in (l.A, l.B)]
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr)
        self.step_idx = 0
        if cfg.activation_checkpointing:
            model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # -- rollouts with optional dynamic sampling ------------------------
    def _rollout(self, tasks: list[Task], seed: int):
        cfg, G = self.cfg, self.cfg.group_size
        prompts = [chat_prompt(self.model, self.system, t.prompt) for t in tasks]
        out = {i: None for i in range(len(tasks))}
        pending, tries, gen_tokens, steps, roll_s, ent, eos = list(range(len(tasks))), 0, 0, 0, 0.0, [], []
        verify_s = 0.0
        while pending:
            r = sample_groups(self.model, [prompts[i] for i in pending], G, temperature=cfg.temperature,
                              max_new=cfg.max_new, seed=seed * 1009 + tries)
            gen_tokens += r.generated_tokens; roll_s += r.seconds; ent.append(r.stats["mean_entropy"])
            eos.append(r.stats["eos_rate"])
            answers = [self.model.decode(t) for t in r.tokens]
            tv = time.perf_counter()
            rewards = self.verifier([tasks[i] for i in pending for _ in range(G)], answers)
            verify_s += time.perf_counter() - tv
            nxt = []
            for j, i in enumerate(pending):
                rows = slice(j * G, (j + 1) * G)
                grp = (r.tokens[rows], r.logprobs[rows], rewards[rows], answers[rows])
                mixed = len(set(grp[2])) > 1
                if mixed or not cfg.dynamic_sampling or tries >= cfg.max_resample:
                    out[i] = grp
                else:
                    nxt.append(i)
            pending, tries = nxt, tries + 1
        return prompts, out, {"generated_tokens": gen_tokens, "rollout_s": roll_s, "verify_s": verify_s,
                              "draws": tries, "mean_entropy": sum(ent) / len(ent), "eos_rate": sum(eos) / len(eos)}

    def step(self, tasks: list[Task]) -> dict:
        cfg, model = self.cfg, self.model
        t_step = time.perf_counter()
        version = model.policy_version
        prompts, groups_raw, rs = self._rollout(tasks, cfg.seed * 100003 + self.step_idx)
        groups, rewards_all, valid = [], [], 0
        for i, (toks, lps, rewards, answers) in groups_raw.items():
            if not all(math.isfinite(r) for r in rewards):
                raise ValueError(f"non-finite reward for task {tasks[i].id}: {rewards}")
            rewards_all += rewards
            valid += sum(1 for t, a in zip(toks, answers) if a.strip())
            adv = group_advantages(rewards, sample_std=cfg.sample_std)
            if adv is None:
                if not cfg.kl_beta:
                    continue           # no policy-gradient signal and no regulariser: exactly zero contribution
                adv = [0.0] * len(rewards)  # with KL the group still regularises: keep it
            keep = [k for k, t in enumerate(toks) if t]
            groups.append(GroupData(tuple(prompts[i]), [tuple(toks[k]) for k in keep], [(1,) * len(toks[k]) for k in keep],
                                    [torch.tensor(lps[k]) for k in keep], [adv[k] for k in keep], policy_version=version))
        need_ref = bool(groups) and (cfg.kl_beta or (cfg.kl_every and self.step_idx % cfg.kl_every == 0))
        t_ref = time.perf_counter()
        if need_ref:
            set_lora_enabled(self.layers, False)
            with torch.no_grad():
                for gd in groups:
                    gd.ref_logprobs = packed_logprobs(model.model, pack_shared(gd.prefix, gd.responses),
                                                      temperature=cfg.temperature, chunk_bytes=cfg.logit_chunk_bytes)
            set_lora_enabled(self.layers, True)
        ref_s = time.perf_counter() - t_ref
        before = [p.detach().clone() for p in self.params]
        self.opt.zero_grad(set_to_none=True)
        ntok = sum(g.ntok() for g in groups)
        st = {"clipped": 0, "tokens": 0, "kl_sum": 0.0, "ratio_max": 1.0, "ratio_min": 1.0}
        t_loss = time.perf_counter()
        model.model.train()
        for gd in groups:
            if gd.policy_version != model.policy_version:
                raise RuntimeError("stale rollout: generated by a different policy version")
            loss, s = packed_grpo_loss(model.model, gd, clip=cfg.clip, clip_high=cfg.clip_high,
                                       temperature=cfg.temperature, ntok_norm=ntok, kl_beta=cfg.kl_beta,
                                       chunk_bytes=cfg.logit_chunk_bytes)
            loss.backward()
            st["clipped"] += s["clipped"]; st["tokens"] += s["tokens"]; st["kl_sum"] += s["kl_sum"]
            st["ratio_max"] = max(st["ratio_max"], s["ratio_max"]); st["ratio_min"] = min(st["ratio_min"], s["ratio_min"])
        model.model.eval()
        gnorm = float(torch.nn.utils.clip_grad_norm_(self.params, cfg.grad_clip)) if groups else 0.0
        if not math.isfinite(gnorm):
            self.opt.zero_grad(set_to_none=True)
            raise FloatingPointError("non-finite gradient: update refused, weights and policy version unchanged")
        if groups:
            self.opt.step()
            model.bump_policy_version()
        loss_s = time.perf_counter() - t_loss
        upd = math.sqrt(sum(float((p.detach() - b).pow(2).sum()) for p, b in zip(self.params, before)))
        kl_mon = None
        if need_ref and not cfg.kl_beta:  # monitoring only: k3 on sampled tokens under the pre-update policy
            kl_mon = 0.0
            for gd in groups:
                for lp_old, lp_ref in zip(gd.old_logprobs, gd.ref_logprobs):
                    d = lp_ref.double() - lp_old.double()
                    kl_mon += float((torch.exp(d) - d - 1).sum())
            kl_mon /= max(ntok, 1)
        n = len(rewards_all)
        mu = sum(rewards_all) / n
        self.step_idx += 1
        return {"step": self.step_idx, "policy_version": model.policy_version, "lr": cfg.lr,
                "reward_mean": mu, "reward_var": sum((r - mu) ** 2 for r in rewards_all) / n,
                "groups": len(groups_raw), "useful_groups": len(groups), "samples": n,
                "valid_completion_rate": valid / n, "eos_rate": rs["eos_rate"], "entropy": rs["mean_entropy"],
                "kl_to_base": (st["kl_sum"] / max(ntok, 1)) if cfg.kl_beta else kl_mon,
                "clip_frac": st["clipped"] / max(st["tokens"], 1), "ratio_max": st["ratio_max"],
                "ratio_min": st["ratio_min"], "grad_norm": gnorm, "update_norm": upd,
                "generated_tokens": rs["generated_tokens"], "draws": rs["draws"], "trained_tokens": ntok,
                "rollout_s": rs["rollout_s"], "verify_s": rs["verify_s"], "ref_s": ref_s, "loss_s": loss_s,
                "step_s": time.perf_counter() - t_step}

    # -- checkpointing -------------------------------------------------------
    def state_dict(self) -> dict:
        return {"lora": [p.detach().clone() for p in self.params], "opt": self.opt.state_dict(),
                "step": self.step_idx, "policy_version": self.model.policy_version, "cfg": asdict(self.cfg),
                "rng": {"torch": torch.get_rng_state(), "python": random.getstate()}}

    def load_state_dict(self, sd: dict) -> None:
        if sd["cfg"] != asdict(self.cfg):
            raise ValueError("checkpoint was written with a different TrainConfig")
        if len(sd["lora"]) != len(self.params) or any(v.shape != p.shape for v, p in zip(sd["lora"], self.params)):
            raise ValueError("checkpoint adapter does not match this model's LoRA layout")
        with torch.no_grad():
            for p, v in zip(self.params, sd["lora"]):
                p.copy_(v)
        self.opt.load_state_dict(sd["opt"])
        self.step_idx, self.model.policy_version = sd["step"], sd["policy_version"]
        torch.set_rng_state(sd["rng"]["torch"]); random.setstate(sd["rng"]["python"])

    def save(self, path) -> None:
        """Atomic: a crash mid-write leaves the previous checkpoint intact."""
        tmp = f"{path}.tmp"
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, path)

    def load(self, path) -> None:
        """weights_only: a checkpoint is data and can never execute code; truncated files raise."""
        self.load_state_dict(torch.load(path, weights_only=True))


@torch.no_grad()
def evaluate(model, tasks: list[Task], verifier: Verifier, *, system: str, k: int = 1, temperature: float = 0.0,
             max_new: int = 256, batch: int = 8, seed: int = 0) -> dict:
    """pass@1 (greedy, k=1) or unbiased pass@k from k samples at `temperature`. Raw decoding: no penalties."""
    rows = []
    for b in range(0, len(tasks), batch):
        chunk = tasks[b:b + batch]
        r = sample_groups(model, [chat_prompt(model, system, t.prompt) for t in chunk], k, temperature=temperature,
                          max_new=max_new, seed=seed + b)
        answers = [model.decode(t) for t in r.tokens]
        rewards = verifier([t for t in chunk for _ in range(k)], answers)
        for j, t in enumerate(chunk):
            c = int(sum(rewards[j * k:(j + 1) * k]))
            rows.append({"id": t.id, "family": t.family, "correct": c, "n": k, "answers": answers[j * k:(j + 1) * k]})
    return {"n": len(rows), "pass_at_k": sum(r["correct"] > 0 for r in rows) / len(rows),
            "mean_success": sum(r["correct"] / r["n"] for r in rows) / len(rows), "rows": rows}
