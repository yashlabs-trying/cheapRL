"""Thin wrapper around a local transformers causal LM: pinned loading, chat templating, and the policy version.

Generation lives in inference.rollout (one batched path); training forwards use `.model` directly.
"""

from __future__ import annotations

from typing import Optional

import torch


class ModelUnavailable(RuntimeError):
    pass


class LocalModel:
    def __init__(self, name: str = "Qwen/Qwen2.5-0.5B-Instruct", *, revision: Optional[str] = None,
                 dtype: torch.dtype = torch.float32, device: str = "cpu", local_files_only: bool = True):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=local_files_only)
            self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype,
                                                              local_files_only=local_files_only)
        except Exception as e:  # pragma: no cover - depends on the local model cache
            raise ModelUnavailable(f"cannot load {name}: {type(e).__name__}: {e}") from e
        self.model.eval().to(device)
        self.name, self.revision, self.device = name, revision or "local", device
        # Incremented after every optimizer step; rollouts carry it so a stale sample can never be trained on.
        self.policy_version = 0

    def bump_policy_version(self) -> int:
        self.policy_version += 1
        return self.policy_version

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return self.tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]

    def apply_chat_template(self, messages: list[dict], *, add_generation_prompt: bool = True) -> list[int]:
        out = self.tokenizer.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=True)
        # transformers 5.x returns a BatchEncoding; the plain id list is under "input_ids"
        return list(out["input_ids"]) if hasattr(out, "keys") else list(out)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)
