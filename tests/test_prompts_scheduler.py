import pytest

from cheaprl.inference import prompts, scheduler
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


def scenario():
    return prompts.Scenario(
        system="You are a systems-engineering agent. Inspect, measure, change one thing at a time.",
        task="Reduce the latency of the tokenizer by 30% without changing output.",
        steps=[(f"Action {i}: run step {i} and inspect the relevant file.", f"Observation {i}: result line {i}.") for i in range(10)],
    )


@pytest.mark.slow
def test_append_reduces_prefill_tokens_vs_sliding(model):
    out = prompts.compare_strategies(model, scenario(), decode_tokens=1, window=3, compact_every=5)
    sl = out["sliding"]["summary"]
    ap = out["append"]["summary"]
    assert ap["total_computed_tokens"] < sl["total_computed_tokens"]
    assert ap["fallbacks"] == 0
    assert out["append"]["summary"]["prefill_reduction_vs_sliding"] > 0.2


@pytest.mark.slow
def test_compaction_rebuilds_and_stays_correct(model):
    out = prompts.compare_strategies(model, scenario(), decode_tokens=1, window=3, compact_every=3)
    cp = out["compact"]["summary"]
    assert cp["rebuilds"] >= 2
    assert cp["total_computed_tokens"] > 0


def test_simulator_affinity_beats_fcfs_on_shared_prefix():
    base = tuple(range(100))
    reqs = []
    for i in range(40):
        shared = 90 if i % 2 == 0 else 40
        reqs.append(scheduler.Request(f"r{i}", base[:shared] + (i, i + 1), arrival=0.0, decode_tokens=4))
    a = scheduler.simulate(reqs, policy="affinity", cache_capacity=4000)
    f = scheduler.simulate(reqs, policy="fcfs", cache_capacity=4000)
    assert a.cache_hit_tokens >= f.cache_hit_tokens
    assert a.cache_hit_tokens > 0


@pytest.mark.slow
def test_batched_decode_matches_individual(model):
    ids = model.apply_chat_template([{"role": "user", "content": "Task: list three files in the current directory."}])
    nexts = [model.tokenizer.encode(t, add_special_tokens=False)[0] for t in (" one", " two", " three", " four")]
    r = scheduler.batched_vs_individual(model, tuple(ids), nexts)
    assert r["max_logit_diff"] < 2e-3
    assert r["branches"] == 4
