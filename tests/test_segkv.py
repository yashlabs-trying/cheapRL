import math

import pytest
import torch

from cheaprl.inference.segkv import SegKV, segmented_attention


def reference(q, kp, vp, ks, vs, lens, scale):
    N, H, T, D = q.shape
    g = H // kp.shape[1]
    outs = []
    for b in range(N):
        L = int(lens[b])
        k = torch.cat([kp[0], ks[b, :, :L]], 1).repeat_interleave(g, 0)
        v = torch.cat([vp[0], vs[b, :, :L]], 1).repeat_interleave(g, 0)
        s = (q[b] @ k.transpose(-1, -2)) * scale  # (H,T,P+L)
        P = kp.shape[2]
        for t in range(T):
            s[:, t, P + L - T + t + 1:] = float("-inf")
        outs.append((torch.softmax(s, -1) @ v).transpose(0, 1))
    return torch.stack(outs)


@pytest.mark.parametrize("N,H,Hkv,T,P,S", [(4, 14, 2, 1, 37, 5), (3, 4, 4, 3, 10, 6), (2, 8, 2, 2, 0, 4),
                                           (5, 6, 3, 1, 50, 1), (8, 14, 2, 1, 128, 32)])
def test_segmented_matches_concatenated(N, H, Hkv, T, P, S):
    torch.manual_seed(0)
    D = 16
    q = torch.randn(N, H, T, D, dtype=torch.float64)
    kp, vp = torch.randn(1, Hkv, P, D, dtype=torch.float64), torch.randn(1, Hkv, P, D, dtype=torch.float64)
    ks, vs = torch.randn(N, Hkv, S, D, dtype=torch.float64), torch.randn(N, Hkv, S, D, dtype=torch.float64)
    lens = torch.full((N,), S)
    scale = 1 / math.sqrt(D)
    out = segmented_attention(q, SegKV(kp, ks, lens, T), SegKV(vp, vs, lens, T), scale)
    ref = reference(q, kp, vp, ks, vs, lens, scale)
    assert (out - ref).abs().max() < 1e-12


def test_large_logits_are_stable():
    torch.manual_seed(1)
    q = torch.randn(2, 2, 1, 8, dtype=torch.float64) * 200
    kp, vp = torch.randn(1, 2, 9, 8, dtype=torch.float64), torch.randn(1, 2, 9, 8, dtype=torch.float64)
    ks, vs = torch.randn(2, 2, 3, 8, dtype=torch.float64), torch.randn(2, 2, 3, 8, dtype=torch.float64)
    lens = torch.full((2,), 3)
    out = segmented_attention(q, SegKV(kp, ks, lens, 1), SegKV(vp, vs, lens, 1), 1.0)
    assert torch.isfinite(out).all()
    assert (out - reference(q, kp, vp, ks, vs, lens, 1.0)).abs().max() < 1e-9
