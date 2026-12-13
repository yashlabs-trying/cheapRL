"""Canonical GRPO path: packed == independent and chunked == unchunked, exactly (fp64 tiny Qwen2)."""
import copy

import pytest
import torch

transformers = pytest.importorskip("transformers")

from cheaprl.training.grpo import (GroupData, group_advantages, independent_grpo_loss, pack_shared,  # noqa: E402
                                   packed_grpo_loss, token_logprobs)


def _fp64_rmsnorm(self, x):  # HF upcasts RMSNorm to fp32, which would cap an fp64 oracle at ~1e-7
    var = x.pow(2).mean(-1, keepdim=True)
    return self.weight * (x * torch.rsqrt(var + self.variance_epsilon))


def tiny_qwen(seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.models.qwen2 import modeling_qwen2
    modeling_qwen2.Qwen2RMSNorm.forward = _fp64_rmsnorm
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=True)
    cfg._attn_implementation = "sdpa"
    return Qwen2ForCausalLM(cfg).double().eval()


def make(seed, P, lens):
    g = torch.Generator().manual_seed(seed)
    prefix = tuple(torch.randint(1, 97, (P,), generator=g).tolist())
    resps = [tuple(torch.randint(1, 97, (L,), generator=g).tolist()) for L in lens]
    masks = [tuple(0 if j % 4 == 3 else 1 for j in range(L)) for L in lens]
    old = [torch.randn(L, dtype=torch.float64) * 0.1 - 2.0 for L in lens]
    advs = [(-1.0) ** i * (1 + 0.5 * i) for i in range(len(lens))]
    return GroupData(prefix, resps, masks, old, advs)


def grads(m):
    return torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])


@pytest.mark.parametrize("P,lens", [(5, [3, 4]), (12, [5, 7, 2, 6]), (20, [4] * 8), (1, [6, 1, 3])])
@pytest.mark.parametrize("chunk", [None, 97 * 4 * 3])  # unchunked, and 3-row chunks under checkpointing
def test_packed_equals_independent(P, lens, chunk):
    m = tiny_qwen()
    gd = make(P + len(lens), P, lens)
    a, b = copy.deepcopy(m), copy.deepcopy(m)
    la, _ = independent_grpo_loss(a, [gd], temperature=0.9, kl_beta=0.0)
    la.backward()
    lb, _ = packed_grpo_loss(b, gd, temperature=0.9, chunk_bytes=chunk)
    lb.backward()
    assert abs(float(la) - float(lb)) < 1e-12
    ga, gb = grads(a), grads(b)
    assert float((ga - gb).abs().max() / ga.abs().max()) < 1e-10


def test_chunked_logprobs_exact_and_grad_exact():
    m = tiny_qwen(1)
    h = torch.randn(11, 32, dtype=torch.float64, requires_grad=True)
    t = torch.randint(0, 97, (11,))
    full = token_logprobs(m.lm_head, h, t, 0.7, chunk_bytes=None)
    (g1,) = torch.autograd.grad(full.sum(), h)
    ch = token_logprobs(m.lm_head, h, t, 0.7, chunk_bytes=97 * 4 * 2)
    (g2,) = torch.autograd.grad(ch.sum(), h)
    assert float((full - ch).abs().max()) < 1e-14 and float((g1 - g2).abs().max()) < 1e-14  # fp64 rounding only


def test_no_sibling_attention():
    b = pack_shared((1, 2, 3), [(4, 5), (6, 7, 8)], dtype=torch.float64)
    (s1, e1), (s2, e2) = b.slices
    assert (b.attn_bias[0, 0, s2:e2, s1:e1] < -1e300).all() and (b.attn_bias[0, 0, s1:e1, s2:e2] < -1e300).all()
    assert b.positions[0, s2:e2].tolist() == [3, 4, 5]


def test_sample_std_is_a_constant_rescale():
    r = [0, 1, 1, 0, 1, 0, 0, 0]
    pop = group_advantages(r, eps=0.0)
    smp = group_advantages(r, sample_std=True, eps=0.0)
    for x, y in zip(pop, smp):
        assert y == pytest.approx(x * ((len(r) - 1) / len(r)) ** 0.5)
