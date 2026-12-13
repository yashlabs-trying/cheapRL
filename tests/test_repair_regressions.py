"""Regression tests for defects found in the repair milestone."""
import pytest
import torch

from cheaprl.training.grpo import GroupData, group_advantages
from cheaprl.training.grpo import objective as _objective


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
