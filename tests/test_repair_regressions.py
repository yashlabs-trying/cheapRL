"""Regression tests for defects found in the repair milestone."""
import random
import types

import pytest
import torch

from cheaprl.inference import kv
from cheaprl.training.grpo_hf import GroupData, _objective, group_advantages


def test_prefix_cache_key_changes_with_policy_version():
    m = types.SimpleNamespace(name="m", revision="r", policy_version=0)
    a = kv._key(m, (1, 2, 3))
    m.policy_version = 1
    assert kv._key(m, (1, 2, 3)) != a  # stale-adapter KV can never hit


def test_zero_variance_group_has_no_advantage():
    assert group_advantages([0, 0, 0, 0]) is None
    assert group_advantages([1, 1, 1, 1]) is None
    adv = group_advantages([0, 1, 0, 1])
    assert adv == pytest.approx([-1, 1, -1, 1], abs=1e-3)
    assert group_advantages([0, 1, 0, 1], scale_by_std=False) == pytest.approx([-.5, .5, -.5, .5])


def test_first_step_ratio_is_one_and_gradient_sign():
    # identical old/new logprobs => ratio 1, nothing clipped; positive advantage lowers loss when logp rises
    lp = torch.tensor([-1.0, -2.0], dtype=torch.float64, requires_grad=True)
    gd = GroupData((1,), [(5, 6)], [(1, 1)], [lp.detach().clone()], [1.0])
    loss, st = _objective([lp], gd, 0.2, None, 2, 0.0)
    loss.backward()
    assert st["clipped"] == 0 and st["ratio_max"] == pytest.approx(1.0)
    assert (lp.grad < 0).all()


def test_extreme_advantage_is_clipped():
    lp = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    gd = GroupData((1,), [(5,)], [(1,)], [torch.tensor([-5.0], dtype=torch.float64)], [1e6])
    loss, st = _objective([lp], gd, 0.2, None, 1, 0.0)
    loss.backward()
    assert st["clipped"] == 1 and float(lp.grad.abs()) == 0.0  # ratio e^5 > 1.2: no gradient


def test_masked_tokens_contribute_nothing():
    lp = torch.tensor([-1.0, -1.0], dtype=torch.float64, requires_grad=True)
    gd = GroupData((1,), [(5, 6)], [(1, 0)], [lp.detach().clone()], [1.0])
    loss, _ = _objective([lp], gd, 0.2, None, 1, 0.0)
    loss.backward()
    assert lp.grad[1] == 0 and lp.grad[0] != 0


def test_agent_task_splits_do_not_leak():
    from cheaprl.benchmarks import agent_tasks as at
    s = at.build_suite({"train": 48, "dev": 8, "test": 16})
    train_prompts = {t.prompt for t in s["train"]}
    for split in ("dev", "test"):
        for t in s[split]:
            if t.family != "config":  # config prompts differ by wording template
                assert t.prompt not in train_prompts
            assert "train" not in t.id
    # repair answer positions are balanced enough that a constant letter is not a strategy
    reps = [t for t in s["train"] if t.family == "repair"]
    counts = {L: sum(t.correct == L for t in reps) for L in "ABCD"}
    assert max(counts.values()) <= 0.4 * len(reps)


def test_nondurable_store_still_rejects_corruption(tmp_path):
    from cheaprl.artifacts import ArtifactStore
    from cheaprl.artifacts.store import ArtifactCorrupt
    s = ArtifactStore(tmp_path / "a", durable=False)
    d = s.put(b"hello")
    s._path(d).write_bytes(b"evil!")
    with pytest.raises(ArtifactCorrupt):
        s.get(d, verify=True)
    s.close()


def test_repaired_engine_runs_each_miss_once_and_stays_correct(tmp_path):
    from cheaprl.benchmarks.runner import BenchEngine
    from cheaprl.benchmarks.tasks import build_tasks
    spec = build_tasks()[0]
    e = BenchEngine(tmp_path / "r", repaired=True)
    r = e.run_task(spec, "cache")
    e.close()
    assert r.ok
    # 1 root verify + 4 distinct branch contents (baseline, fast, cosmetic, broken); no build subprocesses
    assert r.subprocesses == 5


def test_auto_mode_uses_dense_until_mask_budget():
    from cheaprl.training.grpo_hf import GroupData, choose_mode
    def gd(P, N, S):
        return GroupData(tuple(range(P)), [tuple(range(S))] * N, [tuple([1] * S)] * N, [None] * N, [0.0] * N)
    assert choose_mode(gd(256, 8, 16)) == "dense"
    assert choose_mode(gd(2048, 16, 16)) == "dense"     # T=2304: mask 21 MB
    assert choose_mode(gd(8192, 16, 64)) == "tree"      # T=9216: mask 340 MB > 256 MB budget


def test_option_rotation_is_position_invariant():
    """Rotated repair tasks keep the same correct patch; a constant letter is right in exactly one rotation."""
    from cheaprl.benchmarks import agent_tasks as at
    task = next(t for t in at.build_suite({"train": 4, "dev": 4, "test": 4})["test"] if t.family == "repair")
    right = 0
    for k in range(4):
        r = at.rotate_options(task, k)
        assert r.data["patches"]["ABCD".index(r.correct)] == task.data["patches"]["ABCD".index(task.correct)]
        assert at.verify(r, r.correct)["ok"]
        right += r.correct == "A"
    assert right == 1
