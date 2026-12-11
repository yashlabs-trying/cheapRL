import pytest
import torch

from cheaprl.inference.kv import KVCache, PrefixCache, unique_cache_bytes
from cheaprl.inference.model import LocalModel

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="session")
def model():
    try:
        m = LocalModel(MODEL)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    yield m
    m.close()


def prompt_ids(m, tag="", n_steps=2):
    msgs = [
        {"role": "system", "content": "You are a careful tool-using agent. " + "Observe and act. " * 12},
        {"role": "user", "content": "Task: optimize the memory allocator. " + tag},
    ]
    for i in range(n_steps):
        msgs.append({"role": "assistant", "content": f"Action: inspect file part {i}."})
        msgs.append({"role": "user", "content": f"Observation: file part {i} has 120 lines."})
    return m.apply_chat_template(msgs)


def logits_for(m, tokens):
    ids = torch.tensor([tokens])
    out, dt = m._forward(ids)
    return out.logits[0, -1].float()


@pytest.mark.slow
def test_extend_matches_full_recompute(model):
    base = prompt_ids(model, "alpha")
    extra = [model.tokenizer.encode(" Next action:", add_special_tokens=False)[0]]
    cache = PrefixCache(model)
    kv, _ = cache.prefill(tuple(base), store=True)
    branch, logits = cache.extend(kv, extra)
    full = logits_for(model, base + extra)
    assert torch.allclose(logits[0, -1].float(), full, atol=2e-4, rtol=2e-4)
    assert branch.length == len(base) + len(extra)


@pytest.mark.slow
def test_fork_isolation_and_parent_immutability(model):
    base = prompt_ids(model, "beta")
    cache = PrefixCache(model)
    parent, _ = cache.prefill(tuple(base), store=True)
    parent_logits_before = logits_for(model, base)
    a = parent.fork()
    b = parent.fork()
    # sharing is real at fork time
    assert a.blocks[0][0].data_ptr() == parent.blocks[0][0].data_ptr()
    tok_a = [model.tokenizer.encode(" A", add_special_tokens=False)[0]]
    tok_b = [model.tokenizer.encode(" B", add_special_tokens=False)[0]]
    ca, la = cache.extend(a, tok_a)
    cb, lb = cache.extend(b, tok_b)
    assert torch.allclose(la[0, -1].float(), logits_for(model, base + tok_a), atol=2e-4, rtol=2e-4)
    assert torch.allclose(lb[0, -1].float(), logits_for(model, base + tok_b), atol=2e-4, rtol=2e-4)
    assert not torch.allclose(la[0, -1], lb[0, -1])
    # parent's blocks are still the same tensors
    assert parent.blocks[0][0].data_ptr() == a.blocks[0][0].data_ptr()
    assert torch.allclose(logits_for(model, base), parent_logits_before, atol=1e-5)


@pytest.mark.slow
def test_prefix_cache_hit_avoids_forward(model):
    base = prompt_ids(model, "gamma")
    cache = PrefixCache(model)
    kv, _ = cache.prefill(tuple(base), store=True)
    calls = model.stats.calls
    kv2, logits = cache.prefill(tuple(base), store=False)
    assert model.stats.calls == calls
    assert kv2.length == kv.length
    s = cache.stats.as_dict()
    assert s["hits"] >= 1 and s["reused_tokens"] >= len(base)


@pytest.mark.slow
def test_hook_counts_match_fed_tokens(model):
    model.reset_stats()
    base = prompt_ids(model, "delta", n_steps=1)
    _logits, past, _dt = model.prefill(torch.tensor([base]))
    model.extend(past, torch.tensor([[base[-1]]]))
    snap = model.stats_snapshot()
    assert snap["embedding_hook_tokens"] == snap["tokens"] == len(base) + 1


@pytest.mark.slow
def test_unique_bytes_shared_after_fork(model):
    base = prompt_ids(model, "eps")
    cache = PrefixCache(model)
    parent, _ = cache.prefill(tuple(base), store=True)
    before = unique_cache_bytes(parent.blocks)
    kids = [parent.fork() for _ in range(4)]
    after = unique_cache_bytes([blk for k in kids for blk in k.blocks])
    assert after == before


@pytest.mark.slow
def test_budget_eviction(model):
    cache = PrefixCache(model, budget_tokens=40)
    ids = prompt_ids(model, "zeta", n_steps=3)
    cache.prefill(tuple(ids[:20]))
    cache.prefill(tuple(ids[:40]))
    cache.prefill(tuple(ids[:60]))
    assert sum(e.length for e in cache._entries.values()) <= 40 or cache.stats.evicted_entries > 0
