import torch
import pytest

from cheaprl.inference.model import LocalModel
from cheaprl.training.tree_pack import Branch, pack_shared

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="session")
def model():
    try:
        m = LocalModel(MODEL)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    yield m
    m.close()


@pytest.mark.slow
def test_real_model_tree_pack_forward_equivalence(model):
    base = model.apply_chat_template([
        {"role": "system", "content": "You are a careful agent. " + "Read and reason. " * 20},
        {"role": "user", "content": "Task: reduce allocator overhead. Report the next action."},
    ])
    torch.manual_seed(0)
    branches = []
    for i in range(8):
        L = 2 + i % 4
        suf = tuple(torch.randint(0, 1000, (L,)).tolist())
        branches.append(Branch(suf, tuple([1] * L), 1.0))
    batch = pack_shared(base, branches, dtype=torch.float32)
    with torch.no_grad():
        packed = model.model(input_ids=batch.input_ids, attention_mask=batch.attn_bias,
                             position_ids=batch.positions).logits[0]
    p = len(base)
    worst = 0.0
    for (s, e), b in zip(batch.slices, branches):
        ids = torch.tensor([list(base) + list(b.suffix)])
        with torch.no_grad():
            ref = model.model(input_ids=ids).logits[0, p:]
        worst = max(worst, float((packed[s:e] - ref).abs().max()))
    assert worst < 2e-4, worst
