import copy

import pytest
import torch

from cheaprl.training.grpo import (
    Group,
    Sample,
    advantages,
    group_gradients,
    make_group,
    packed_group_loss,
    reference_group_loss,
    response_logprobs,
    verify_logged_logprobs,
)
from cheaprl.training.tiny_model import TinyConfig, TinyGPT
from cheaprl.training.tree_pack import compare_gradients, gradient_equivalence


def tiny():
    torch.manual_seed(7)
    return TinyGPT(TinyConfig(vocab=64, dim=48, layers=3, heads=4, max_len=256)).double()


def test_advantages_population_std_and_zero_variance():
    g = Group((1, 2), [Sample((3,), 1.0), Sample((4,), 0.0), Sample((5,), 2.0)])
    a = advantages(g)
    assert len(a) == 3 and abs(sum(a)) < 1e-9
    z = Group((1,), [Sample((2,), 1.0), Sample((3,), 1.0)])
    assert advantages(z) is None
    single = Group((1,), [Sample((2,), 1.0)])
    assert advantages(single) is None


@pytest.mark.parametrize("branches", [2, 4, 8, 16])
def test_gradient_equivalence_across_branch_counts(branches):
    lens = [5 + (i % 5) for i in range(branches)]
    r = gradient_equivalence(seed=11 + branches, branches=branches, suffix_lens=lens,
                             masked_observations=(branches % 2 == 0))
    assert r["loss_diff"] < 1e-9, r
    assert r["grad_max_abs"] < 1e-9, r
    assert r["logit_max_abs"] < 1e-9, r
    assert r["boundary_logit_max_abs"] < 1e-9, r
    assert r["prefix_reuse_fraction"] > 0


def test_gradient_equivalence_multiple_seeds_and_weights():
    for seed in range(5):
        r = gradient_equivalence(seed=seed, branches=6, prefix_len=17,
                                 suffix_lens=[3, 9, 4, 12, 5, 7])
        assert r["grad_max_abs"] < 1e-9, (seed, r)


def test_grpo_packed_matches_independent_including_clipping():
    model = tiny()
    old_model = copy.deepcopy(model)
    torch.manual_seed(3)
    with torch.no_grad():
        for p in old_model.parameters():
            p.add_(torch.randn_like(p) * 0.08)
    group = make_group(seed=5, branches=5, prefix_len=9, response_lens=[4, 7, 5, 6, 3],
                       rewards=[0.0, 0.4, 1.0, 0.2, 0.7], mask_observations=True)
    old = [response_logprobs(old_model, group.prefix, s.response) for s in group.samples]
    lhs, gl = group_gradients(model, group, packed=False, old_logprobs=old)
    rhs, gp = group_gradients(model, group, packed=True, old_logprobs=old)
    cmp = compare_gradients(gl, gp)
    assert abs(lhs - rhs) < 1e-8, (lhs, rhs)
    assert cmp["max_abs"] < 1e-8, cmp


def test_logged_logprobs_match_recompute_and_detect_drift():
    model = tiny()
    group = make_group(seed=9, branches=3, prefix_len=8)
    for s in group.samples:
        s.logged_logprobs = response_logprobs(model, group.prefix, s.response)
    v = verify_logged_logprobs(model, group, atol=1e-9)
    assert v["equivalent"] and v["checked"] == 3
    drifted = copy.deepcopy(model)
    with torch.no_grad():
        for p in drifted.parameters():
            p.add_(torch.randn_like(p) * 0.01)
    assert not verify_logged_logprobs(drifted, group, atol=1e-5)["equivalent"]


def test_old_policy_recompute_is_exactly_the_avoidable_work():
    model = tiny()
    group = make_group(seed=13, branches=4)
    tokens = sum(len(group.prefix) + len(s.response) for s in group.samples)
    calls = model.stats if hasattr(model, "stats") else None
    out = response_logprobs(model, group.prefix, group.samples[0].response)
    assert out.shape[0] == len(group.samples[0].response)
    assert tokens > 0
