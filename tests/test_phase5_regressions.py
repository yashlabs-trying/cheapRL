"""Phase 5 regression list (spec section 26) not covered elsewhere: non-finite and large rewards, failure mid-step
(e.g. OOM), non-finite gradients, checkpoint corruption / invalid adapter layout, chunked-loss boundaries, malformed
model outputs. Tiny fp64 model + stub verifier: no sandbox, no download."""
import math
from dataclasses import dataclass

import pytest
import torch

pytest.importorskip("transformers")

import cheaprl.training.trainer as trainer_mod  # noqa: E402
from cheaprl.training.grpo import group_advantages, token_logprobs  # noqa: E402
from cheaprl.training.trainer import Task, TrainConfig, Verifier  # noqa: E402
from test_trainer import TASKS, StubVerifier, make  # noqa: E402

CFG = dict(lr=1e-2, group_size=4, max_new=6, kl_every=0)


def snapshot(tr):
    return [p.detach().clone() for p in tr.params]


def unchanged(tr, before):
    return all(torch.equal(p, b) for p, b in zip(tr.params, before))


class NanVerifier(StubVerifier):
    def __call__(self, tasks, answers):
        r = super().__call__(tasks, answers)
        r[0] = float("nan")
        return r


def test_nonfinite_reward_is_refused_before_any_update():
    m, tr = make(TrainConfig(**CFG), NanVerifier())
    before = snapshot(tr)
    with pytest.raises(ValueError, match="non-finite reward"):
        tr.step(TASKS)
    assert unchanged(tr, before) and m.policy_version == 0


def test_large_rewards_give_finite_scale_invariant_advantages():
    a = group_advantages([0.0, 1e30, 0.0, 1e30])
    assert a == pytest.approx([-1.0, 1.0, -1.0, 1.0])
    r = [x * 1e20 for x in (0.3, 1.7, -2.0, 5.0)]  # at large scale eps (1e-4) is negligible: exact z-scores
    mu = sum(r) / 4
    sd = math.sqrt(sum((x - mu) ** 2 for x in r) / 4)
    assert group_advantages(r) == pytest.approx([(x - mu) / sd for x in r], rel=1e-12)
    assert group_advantages([1e30] * 4) is None  # zero variance at any scale


def test_failure_mid_step_leaves_weights_and_version_intact(monkeypatch):
    """An exception inside the update (OOM is a RuntimeError) must not half-apply a step; the next step works."""
    m, tr = make(TrainConfig(**CFG))
    before = snapshot(tr)
    real = trainer_mod.packed_grpo_loss
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("CPU out of memory (simulated)")
        return real(*a, **k)

    monkeypatch.setattr(trainer_mod, "packed_grpo_loss", boom)
    with pytest.raises(RuntimeError, match="out of memory"):
        tr.step(TASKS)
    assert unchanged(tr, before) and m.policy_version == 0
    rec = tr.step(TASKS)
    assert rec["useful_groups"] > 0 and m.policy_version == 1 and not unchanged(tr, before)


def test_nonfinite_gradient_refuses_update(monkeypatch):
    m, tr = make(TrainConfig(**CFG))
    before = snapshot(tr)
    real = trainer_mod.packed_grpo_loss
    monkeypatch.setattr(trainer_mod, "packed_grpo_loss", lambda *a, **k: (lambda l, s: (l * float("nan"), s))(*real(*a, **k)))
    with pytest.raises(FloatingPointError):
        tr.step(TASKS)
    assert unchanged(tr, before) and m.policy_version == 0
    assert all(p.grad is None for p in tr.params)


def test_checkpoint_is_atomic_safe_and_rejects_corruption(tmp_path):
    m, tr = make(TrainConfig(**CFG))
    tr.step(TASKS)
    ck = tmp_path / "state.pt"
    tr.save(ck)
    assert ck.exists() and not (tmp_path / "state.pt.tmp").exists()
    m2, tr2 = make(TrainConfig(**CFG))
    tr2.load(ck)  # weights_only=True load succeeds on our own format
    assert all(torch.equal(a, b) for a, b in zip(tr.params, tr2.params)) and m2.policy_version == m.policy_version
    bad = tmp_path / "truncated.pt"
    bad.write_bytes(ck.read_bytes()[: ck.stat().st_size // 2])
    m3, tr3 = make(TrainConfig(**CFG))
    before = snapshot(tr3)
    with pytest.raises(Exception):
        tr3.load(bad)
    assert unchanged(tr3, before) and m3.policy_version == 0
    sd = torch.load(ck, weights_only=True)
    sd["lora"] = sd["lora"][:-1]  # wrong adapter layout (e.g. a checkpoint from another model)
    torch.save(sd, tmp_path / "wrong.pt")
    with pytest.raises(ValueError, match="LoRA layout"):
        tr3.load(tmp_path / "wrong.pt")


@pytest.mark.parametrize("n", [1, 5, 6, 7, 13])
@pytest.mark.parametrize("rows_per_chunk", [1, 5, 6, 7])
def test_chunked_logprobs_at_chunk_boundaries(n, rows_per_chunk):
    vocab, d = 11, 4
    head = torch.nn.Linear(d, vocab, bias=False).double()
    torch.manual_seed(n * 10 + rows_per_chunk)
    h = torch.randn(n, d, dtype=torch.float64, requires_grad=True)
    tgt = torch.randint(0, vocab, (n,))
    full = token_logprobs(head, h, tgt, 0.7, chunk_bytes=None)
    (g_full,) = torch.autograd.grad(full.sum(), h)
    ch = token_logprobs(head, h, tgt, 0.7, chunk_bytes=rows_per_chunk * vocab * 4)
    (g_ch,) = torch.autograd.grad(ch.sum(), h)
    assert ch.shape == (n,)
    assert torch.allclose(ch, full, atol=1e-14, rtol=0) and torch.allclose(g_ch, g_full, atol=1e-14, rtol=0)


@dataclass(frozen=True)
class _Limits:
    timeout_s: int = 10


class RecordingSandbox:
    limits = _Limits()

    def __init__(self):
        self.jobs = []

    def run_many(self, jobs):
        self.jobs += jobs
        return [{"rc": 0 if files["answer.txt"] == "ok" else 1} for files, _ in jobs]


def test_malformed_model_outputs_are_scored_not_crashing():
    sb = RecordingSandbox()
    v = Verifier(sb)
    task = Task(id="t", prompt="p", files={"test.py": "pass"})
    answers = ["", "\ud800lone surrogate", "nul\x00byte", "x" * 1_000_000, "ok", "ok"]
    r = v([task] * len(answers), answers)
    assert r == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    assert v.executed == 5 and v.reused == 1  # identical answers executed once
    for files, _ in sb.jobs:
        files["answer.txt"].encode("utf-8")  # every job is valid UTF-8 text for the sandbox
    assert all(math.isfinite(x) for x in r)
