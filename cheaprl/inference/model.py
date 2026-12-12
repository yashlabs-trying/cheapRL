"""A small, honest wrapper around a local transformers model.

The wrapper keeps the model in eval mode, records every forward call and the
number of tokens that actually entered the network (via a hook on the embedding
layer, not a self-reported counter), and exposes prefill/extend operations that
the KV layer builds on.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Optional

import torch


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class ForwardStats:
    calls: int = 0
    tokens: int = 0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    seconds: float = 0.0
    peak_cache_bytes: int = 0


@dataclass
class ModelInfo:
    name: str
    revision: str
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    dtype: str
    device: str


class LocalModel:
    def __init__(self, name: str = "Qwen/Qwen2.5-0.5B-Instruct", *, revision: Optional[str] = None,
                 dtype: torch.dtype = torch.float32, device: str = "cpu", local_files_only: bool = True):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.fallback_used = False
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                name, revision=revision, local_files_only=local_files_only
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                name, revision=revision, torch_dtype=dtype, local_files_only=local_files_only
            )
        except Exception as e:  # pragma: no cover - depends on local cache
            raise ModelUnavailable(f"cannot load {name}: {type(e).__name__}: {e}") from e
        self.model.eval()
        self.model.to(device)
        self.device = device
        self.name = name
        self.revision = revision or "local"
        cfg = self.model.config
        self.info = ModelInfo(
            name=name,
            revision=self.revision,
            layers=cfg.num_hidden_layers,
            hidden=cfg.hidden_size,
            heads=cfg.num_attention_heads,
            kv_heads=getattr(cfg, "num_key_value_heads", cfg.num_attention_heads),
            head_dim=getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
            vocab=cfg.vocab_size,
            dtype=str(dtype),
            device=device,
        )
        self.stats = ForwardStats()
        # Weight identity for KV reuse: bump after every optimizer step / adapter
        # load so cached prefix states computed with old weights can never hit.
        self.policy_version = 0
        self._hook_tokens = 0
        self._hook = self.model.model.embed_tokens.register_forward_hook(self._count_tokens)
        self.context_limit = getattr(cfg, "max_position_embeddings", 32768)

    def _count_tokens(self, module, args, output):
        x = args[0] if args else None
        if x is not None and hasattr(x, "numel"):
            self._hook_tokens += int(x.numel())

    def bump_policy_version(self) -> int:
        self.policy_version += 1
        return self.policy_version

    def close(self):
        try:
            self._hook.remove()
        except Exception:
            pass

    # -- low level -------------------------------------------------------
    def _forward(self, input_ids: torch.Tensor, past=None, cache_position: Optional[torch.Tensor] = None):
        kwargs = dict(input_ids=input_ids, use_cache=True)
        if past is not None:
            kwargs["past_key_values"] = past
            if cache_position is None:
                cache_position = torch.arange(past.get_seq_length(), past.get_seq_length() + input_ids.shape[1])
            kwargs["cache_position"] = cache_position
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model(**kwargs)
        dt = time.perf_counter() - t0
        n = int(input_ids.numel())
        self.stats.calls += 1
        self.stats.tokens += n
        self.stats.seconds += dt
        if past is None or past.get_seq_length() == 0:
            self.stats.prefill_tokens += n
        else:
            self.stats.prefill_tokens += n
        return out, dt

    def prefill(self, input_ids: torch.Tensor):
        out, dt = self._forward(input_ids)
        return out.logits, out.past_key_values, dt

    def extend(self, cache, input_ids: torch.Tensor):
        out, dt = self._forward(input_ids, past=cache)
        return out.logits, out.past_key_values, dt

    # -- convenience -----------------------------------------------------
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return self.tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]

    def apply_chat_template(self, messages: list[dict], *, add_generation_prompt: bool = True) -> list[int]:
        out = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, tokenize=True
        )
        # transformers 5.x returns a BatchEncoding whose positional entries are
        # tokenizers.Encoding objects; the plain id list is under "input_ids".
        if hasattr(out, "input_ids"):
            return list(out["input_ids"])
        if isinstance(out, dict):
            return list(out["input_ids"])
        return list(out)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)


    # -- generation ------------------------------------------------------
    def generate(self, input_ids: list[int], *, max_new_tokens: int = 8,
                 temperature: float = 0.0, top_p: float = 1.0,
                 rng: Optional[torch.Generator] = None, stop: Optional[set[int]] = None):
        """Autoregressive generation with exact token logprobs.

        Returns (new_tokens, logprobs, seconds, computed_tokens). `computed_tokens`
        is what the embedding hook saw, i.e. actual model work.

        Logprobs are those of the behavior (sampling) distribution: log softmax of
        logits / temperature (T=1 for greedy). Generation stops at EOS (included).
        """
        stop = {self.tokenizer.eos_token_id} if stop is None else stop
        ids = torch.tensor([list(input_ids)], dtype=torch.long)
        t0 = time.perf_counter()
        hook0 = self._hook_tokens
        logits, past, _dt = self.prefill(ids)
        cache = past
        produced: list[int] = []
        lps: list[float] = []
        for _ in range(max_new_tokens):
            lg = logits[0, -1].double()
            logp = torch.log_softmax(lg / (temperature if temperature > 0 else 1.0), -1)
            if temperature <= 0:
                tok = int(torch.argmax(lg))
            else:
                scaled = lg / max(temperature, 1e-6)
                probs = torch.softmax(scaled, -1)
                if top_p < 1.0:
                    sorted_p, order = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sorted_p, 0)
                    keep = cum - sorted_p < top_p
                    keep[0] = True
                    probs = torch.zeros_like(probs).scatter(0, order[keep], sorted_p[keep])
                    probs = probs / probs.sum()
                tok = int(torch.multinomial(probs, 1, generator=rng))
            produced.append(tok)
            lps.append(float(logp[tok]))
            if tok in stop:
                break
            logits, past, _dt = self.extend(cache, torch.tensor([[tok]]))
            cache = past
        return produced, lps, time.perf_counter() - t0, self._hook_tokens - hook0

    def stats_snapshot(self) -> dict:
        return {
            "calls": self.stats.calls,
            "tokens": self.stats.tokens,
            "prefill_tokens": self.stats.prefill_tokens,
            "embedding_hook_tokens": self._hook_tokens,
            "forward_seconds": round(self.stats.seconds, 6),
            "model": self.info.__dict__,
        }

    def reset_stats(self):
        self.stats = ForwardStats()
        self._hook_tokens = 0
