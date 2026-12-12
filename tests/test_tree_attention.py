"""Segmented tree attention == dense packed == independent (fp64, tiny HF Qwen2)."""
import copy

import pytest
import torch

transformers = pytest.importorskip("transformers")

from cheaprl.training import tree_attention as ta
from cheaprl.training.tree_pack import Branch, pack_shared
from cheaprl.training.grpo_hf import GroupData, independent_grpo_loss, packed_grpo_loss


def _fp64_rmsnorm(self, x):
    # HF upcasts RMSNorm to float32, which caps an fp64 oracle at ~1e-7 relative
    var = x.pow(2).mean(-1, keepdim=True)
    return self.weight * (x * torch.rsqrt(var + self.variance_epsilon))


def tiny_qwen(seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.models.qwen2 import modeling_qwen2
    modeling_qwen2.Qwen2RMSNorm.forward = _fp64_rmsnorm
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      tie_word_embeddings=True)
    cfg._attn_implementation = "sdpa"
    m = Qwen2ForCausalLM(cfg).double().eval()
    return m


def make(seed, N, P, lens):
    g = torch.Generator().manual_seed(seed)
    prefix = tuple(torch.randint(1, 97, (P,), generator=g).tolist())
    bs = []
    for i, L in enumerate(lens):
        suf = tuple(torch.randint(1, 97, (L,), generator=g).tolist())
        mask = tuple(0 if (j % 4 == 3) else 1 for j in range(L))  # masked observation tokens
        bs.append(Branch(suf, mask, 1.0))
    return prefix, bs


@pytest.mark.parametrize("N,P,lens", [(2, 5, [3, 4]), (4, 12, [5, 7, 2, 6]), (8, 20, [4] * 8), (3, 1, [6, 1, 3])])
def test_tree_logits_and_grads_match(N, P, lens):
    ta.register()
    m = tiny_qwen()
    prefix, bs = make(N + P, N, P, lens)
    old = [torch.randn(len(b.suffix), dtype=torch.float64) * 0.1 - 2.0 for b in bs]
    advs = [(-1.0) ** i * (1 + 0.5 * i) for i in range(N)]  # mixed signs, unequal weights
    gd = GroupData(prefix, [b.suffix for b in bs], [b.mask() for b in bs], old, advs)

    # independent reference
    ref = copy.deepcopy(m)
    l_ref, _ = independent_grpo_loss(ref, [gd], clip=0.2, temperature=1.0)
    l_ref.backward()
    # dense packed
    den = copy.deepcopy(m)
    l_den, _ = packed_grpo_loss(den, gd, mode="dense", clip=0.2)
    l_den.backward()
    # segmented tree
    tre = copy.deepcopy(m)
    l_tre, _ = packed_grpo_loss(tre, gd, mode="tree", clip=0.2)
    l_tre.backward()

    assert abs(float(l_ref) - float(l_den)) < 1e-12
    assert abs(float(l_ref) - float(l_tre)) < 1e-12
    for (n, a), b, c in zip(ref.named_parameters(), den.parameters(), tre.parameters()):
        assert (a.grad - b.grad).abs().max() < 1e-11, n
        assert (a.grad - c.grad).abs().max() < 1e-11, n


def test_active_clipping_matches():
    ta.register()
    m = tiny_qwen(3)
    prefix, bs = make(11, 4, 9, [5, 3, 6, 4])
    # old logprobs far from current -> ratios outside [0.8, 1.2] -> clipping active
    old = [torch.full((len(b.suffix),), -9.0, dtype=torch.float64) for b in bs]
    advs = [1.0, -1.0, 0.5, -0.5]
    gd = GroupData(prefix, [b.suffix for b in bs], [b.mask() for b in bs], old, advs)
    ref = copy.deepcopy(m)
    l_ref, st = independent_grpo_loss(ref, [gd], clip=0.2, temperature=1.0)
    l_ref.backward()
    assert st["clipped"] > 0
    tre = copy.deepcopy(m)
    l_tre, _ = packed_grpo_loss(tre, gd, mode="tree", clip=0.2)
    l_tre.backward()
    assert abs(float(l_ref) - float(l_tre)) < 1e-12
    for a, c in zip(ref.parameters(), tre.parameters()):
        assert (a.grad - c.grad).abs().max() < 1e-11


def test_no_sibling_leakage():
    """Changing branch 1's tokens must not change branch 0's logits."""
    ta.register()
    m = tiny_qwen(5)
    prefix, bs = make(7, 3, 6, [4, 4, 4])
    tb, lay = ta.pack_tree(prefix, bs, pad_id=0)
    with torch.no_grad():
        a = ta.tree_logits(m, tb, lay)
    bs2 = [bs[0], Branch(tuple((t + 1) % 97 for t in bs[1].suffix), bs[1].loss_mask), bs[2]]
    tb2, _ = ta.pack_tree(prefix, bs2, pad_id=0)
    with torch.no_grad():
        b = ta.tree_logits(m, tb2, lay)
    s0, e0 = tb.slices[0]
    assert (a[0, :e0] - b[0, :e0]).abs().max() == 0
    s1, e1 = tb.slices[1]
    assert (a[0, s1:e1] - b[0, s1:e1]).abs().max() > 0
