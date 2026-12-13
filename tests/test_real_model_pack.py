"""Real Qwen2.5-0.5B: the packed shared-prompt forward equals solo forwards, and batched sampling equals raw greedy."""
import pytest
import torch

from cheaprl.inference.model import LocalModel
from cheaprl.inference.rollout import sample_groups
from cheaprl.training.grpo import pack_shared

REV = "7ae557604adf67be50417f59c2c2f167def9a775"


@pytest.fixture(scope="session")
def model():
    try:
        return LocalModel(revision=REV)
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")


def _prompt(m, user):
    return m.apply_chat_template([{"role": "system", "content": "You are a careful agent. " + "Read and reason. " * 20},
                                  {"role": "user", "content": user}])


@pytest.mark.slow
@pytest.mark.model
def test_packed_forward_equals_solo(model):
    base = _prompt(model, "Task: reduce allocator overhead. Report the next action.")
    g = torch.Generator().manual_seed(0)
    resps = [tuple(torch.randint(0, 1000, (2 + i % 4,), generator=g).tolist()) for i in range(8)]
    b = pack_shared(base, resps, dtype=torch.float32)
    with torch.no_grad():
        packed = model.model(input_ids=b.input_ids, attention_mask=b.attn_bias, position_ids=b.positions).logits[0]
        worst = 0.0
        for (s, e), r in zip(b.slices, resps):
            ref = model.model(input_ids=torch.tensor([list(base) + list(r)])).logits[0, len(base):]
            worst = max(worst, float((packed[s:e] - ref).abs().max()))
    assert worst < 2e-4, worst


@pytest.mark.slow
@pytest.mark.model
def test_batched_greedy_equals_raw_hf_greedy(model):
    prompts = [_prompt(model, "Name a prime number."), _prompt(model, "Write `def f(x): return x*2` and explain.")]
    r = sample_groups(model, prompts, 2, temperature=0.0, max_new=24, seed=0)
    for i, p in enumerate(prompts):
        with torch.no_grad():
            ref = model.model.generate(input_ids=torch.tensor([p]), attention_mask=torch.ones(1, len(p), dtype=torch.long),
                                       max_new_tokens=24, do_sample=False, repetition_penalty=1.0, top_k=None,
                                       top_p=None, temperature=None, pad_token_id=model.tokenizer.eos_token_id)
        want = ref[0, len(p):].tolist()
        for row in (2 * i, 2 * i + 1):
            assert r.tokens[row] == want[:len(r.tokens[row])] and len(r.tokens[row]) == len(want)
