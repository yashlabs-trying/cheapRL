"""Canonical trainer on a tiny fp64 Qwen2 with a stub verifier (no sandbox, no download)."""
import pytest
import torch

pytest.importorskip("transformers")

from cheaprl.training.lora import inject_lora  # noqa: E402
from cheaprl.training.trainer import Task, TrainConfig, Trainer  # noqa: E402
from test_grpo_exact import tiny_qwen  # noqa: E402


class Tok:
    eos_token_id, pad_token_id = 1, 0


class TinyLM:
    def __init__(self):
        self.model, self.tokenizer, self.policy_version = tiny_qwen(3), Tok(), 0

    def bump_policy_version(self):
        self.policy_version += 1
        return self.policy_version

    def apply_chat_template(self, msgs):
        return [2 + (ord(c) % 90) for c in msgs[-1]["content"]][:12]

    def decode(self, ids):
        return " ".join(map(str, ids))


class StubVerifier:
    """Reward 1 when the answer's first token is even: mixed groups at T=1."""
    executed = reused = 0
    seconds = 0.0

    def __init__(self, hook=None):
        self.hook = hook

    def __call__(self, tasks, answers):
        if self.hook:
            self.hook()
        return [float(bool(a) and int(a.split()[0]) % 2 == 0) for a in answers]


def make(cfg, verifier=None):
    m = TinyLM()
    layers = inject_lora(m.model, rank=2, alpha=4)
    for l in layers:
        torch.nn.init.normal_(l.B, std=1e-2)
        l.A.data = l.A.data.double(); l.B.data = l.B.data.double()
    return m, Trainer(m, layers, cfg, verifier or StubVerifier(), system="s")


TASKS = [Task(id=f"t{i}", prompt=f"prompt number {i}") for i in range(3)]


def test_step_updates_and_bumps_version():
    m, tr = make(TrainConfig(lr=1e-2, group_size=4, max_new=6, kl_every=1))
    rec = tr.step(TASKS)
    assert rec["useful_groups"] > 0 and rec["update_norm"] > 0 and m.policy_version == 1
    assert rec["kl_to_base"] is not None and rec["kl_to_base"] >= 0
    for k in ("reward_mean", "entropy", "clip_frac", "grad_norm", "eos_rate", "valid_completion_rate"):
        assert rec[k] == rec[k]  # finite, not NaN


def test_stale_rollout_is_refused():
    holder = {}
    m, tr = make(TrainConfig(lr=1e-2, group_size=4, max_new=6), StubVerifier(hook=lambda: holder["m"].bump_policy_version()))
    holder["m"] = m
    with pytest.raises(RuntimeError, match="stale"):
        tr.step(TASKS)


def test_zero_variance_groups_dropped_without_kl_kept_with_kl():
    class Const(StubVerifier):
        def __call__(self, tasks, answers):
            return [1.0] * len(answers)
    _, tr = make(TrainConfig(group_size=4, max_new=4, kl_every=0), Const())
    assert tr.step(TASKS)["useful_groups"] == 0
    _, tr = make(TrainConfig(group_size=4, max_new=4, kl_beta=0.1), Const())
    rec = tr.step(TASKS)
    assert rec["useful_groups"] == len(TASKS) and rec["grad_norm"] > 0  # KL still regularises


def test_checkpoint_roundtrip_refuses_changed_config():
    _, tr = make(TrainConfig(lr=1e-2, group_size=4, max_new=4))
    tr.step(TASKS)
    sd = tr.state_dict()
    _, tr2 = make(TrainConfig(lr=1e-2, group_size=4, max_new=4))
    tr2.load_state_dict(sd)
    assert tr2.step_idx == 1 and all(torch.equal(a, b) for a, b in zip(tr.params, tr2.params))
    _, tr3 = make(TrainConfig(lr=2e-2, group_size=4, max_new=4))
    with pytest.raises(ValueError):
        tr3.load_state_dict(sd)


def test_rollout_compaction_is_exact_for_greedy():
    from cheaprl.inference.rollout import sample_groups
    m = TinyLM()
    prompts = [[5, 6, 7], [8, 9, 10, 11, 12], [13], [40, 41]]  # rows 9-11 outlive the others
    eos = tuple(range(1, 30))  # many stop tokens: rows finish at different steps
    runs = [sample_groups(m, prompts, 3, temperature=0.0, max_new=12, seed=0, eos_ids=eos, compact=c)
            for c in (0, 0.25, 1e-9)]
    assert runs[2].stats["compactions"] > 0
    for r in runs[1:]:
        assert r.tokens == runs[0].tokens
        assert all(max((abs(a - b) for a, b in zip(x, y)), default=0) < 1e-6 for x, y in zip(r.logprobs, runs[0].logprobs))
        assert r.stats["decode_slots"] <= runs[0].stats["decode_slots"]
