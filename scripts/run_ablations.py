"""Controlled ablation measurements for the reports.

Sections:
  env        memory/filesystem branch, snapshot and restore cost
  model      prompt strategy A/B/C and batched vs individual decode
  training   packed vs independent token work and backward time
  schedule   synchronous vs pipelined, FCFS vs prefix affinity (synthetic)
  engine     cold/warm suite numbers loaded from results/engine_summary.json
"""

import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from cheaprl.artifacts import ArtifactStore
from cheaprl.benchmarks.runner import materialize, run_check
from cheaprl.benchmarks.tasks import build_tasks
from cheaprl.environments import FsEnv, MemoryEnv, backend_report
from cheaprl.inference import prompts, batching
sys.path.insert(0, str(Path(__file__).resolve().parent / 'repair'))
import legacy_affinity_sim  # frozen simulator, evidence only
from cheaprl.inference.model import LocalModel
from cheaprl.scheduling import Pipeline, WorkItem, synchronous
from cheaprl.training.tree_pack import Branch, gradient_equivalence, pack_shared, packed_gradients
from cheaprl.training.tiny_model import TinyConfig, TinyGPT
from cheaprl.training.tree_pack import independent_gradients

OUT = Path("results")
OUT.mkdir(exist_ok=True)


def env_section():
    root = MemoryEnv({f"k{i}": i for i in range(1000)})
    t0 = time.perf_counter()
    kids = [root.fork() for _ in range(1000)]
    fork_ms = (time.perf_counter() - t0) / 1000 * 1000
    snap = root.snapshot()
    t0 = time.perf_counter()
    MemoryEnv.restore(snap)
    restore_ms = (time.perf_counter() - t0) * 1000

    ws = FsEnv(Path(tempfile.mkdtemp()) / "ws")
    for i in range(40):
        ws.write(f"src/f{i}.py", f"x = {i}\n")
    t0 = time.perf_counter()
    snapb = ws.snapshot()
    snap_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    dest = FsEnv.restore(snapb, Path(tempfile.mkdtemp()) / "restored")
    restore_fs_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    branch = ws.clone(Path(tempfile.mkdtemp()) / "branch", strategy="copy")
    clone_ms = (time.perf_counter() - t0) * 1000
    return {
        "memory_fork_ms_mean": fork_ms,
        "memory_restore_ms": restore_ms,
        "fs_snapshot_ms_40_files": snap_ms,
        "fs_restore_ms_40_files": restore_fs_ms,
        "fs_clone_ms_40_files": clone_ms,
        "snapshot_bytes": len(snapb),
        "backends": backend_report(),
    }


def model_section(model):
    sc = prompts.Scenario(
        system="You are a systems-engineering agent. Inspect, measure, change one thing at a time.",
        task="Reduce tokenizer latency by 30% without changing output.",
        steps=[(f"Action {i}: inspect file {i} and run the benchmark.", f"Observation {i}: line {i} shows 42.") for i in range(14)],
    )
    t0 = time.perf_counter()
    strategies = prompts.compare_strategies(model, sc, decode_tokens=2, window=4, compact_every=6)
    strat_s = time.perf_counter() - t0
    base = strategies["sliding"]["summary"]["total_computed_tokens"]
    for k in ("append", "compact"):
        strategies[k]["summary"]["prefill_reduction_vs_sliding"] = 1 - strategies[k]["summary"]["total_computed_tokens"] / base
    ids = model.apply_chat_template([{"role": "user", "content": "Task: list three files."}])
    nexts = [model.tokenizer.encode(t, add_special_tokens=False)[0] for t in (" a", " b", " c", " d", " e", " f", " g", " h")]
    batched = batching.batched_vs_individual(model, tuple(ids), nexts)
    return {
        "scenario_turns": len(sc.steps),
        "strategies": {k: v["summary"] for k, v in strategies.items()},
        "batched": batched,
        "seconds": round(strat_s, 2),
        "model": model.info.__dict__,
    }


def training_section():
    torch.manual_seed(0)
    model = TinyGPT(TinyConfig(vocab=64, dim=48, layers=3, heads=4, max_len=256)).double()
    gen = torch.Generator().manual_seed(2)
    prefix = tuple(torch.randint(0, 64, (24,), generator=gen).tolist())
    branches = [Branch(tuple(torch.randint(0, 64, (8,), generator=gen).tolist()), tuple([1] * 8), 1.0) for _ in range(8)]
    reps = 10
    t0 = time.perf_counter()
    for _ in range(reps):
        independent_gradients(model, prefix, branches)
    ind_s = (time.perf_counter() - t0) / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        packed_gradients(model, prefix, branches)
    pack_s = (time.perf_counter() - t0) / reps
    eq8 = gradient_equivalence(seed=29, branches=8, suffix_lens=[6] * 8)
    eq16 = gradient_equivalence(seed=31, branches=16, suffix_lens=[5 + i % 4 for i in range(16)])
    return {
        "gradient_equivalence_8": eq8,
        "gradient_equivalence_16": eq16,
        "independent_backward_s": ind_s,
        "packed_backward_s": pack_s,
        "backward_speedup": ind_s / pack_s if pack_s else None,
        "token_reduction": 1 - eq8["tokens_packed"] / eq8["tokens_independent"],
        "grad_max_abs": max(eq8["grad_max_abs"], eq16["grad_max_abs"]),
    }


def schedule_section():
    base = tuple(range(140))
    reqs = [legacy_affinity_sim.Request(f"r{i}", base[:120] + (i % 7, i % 11), arrival=i * 0.01, decode_tokens=8) for i in range(48)]
    fcfs = legacy_affinity_sim.simulate(reqs, policy="fcfs", cache_capacity=5000)
    aff = legacy_affinity_sim.simulate(reqs, policy="affinity", cache_capacity=5000)

    def sleeper(ms):
        def fn(item):
            time.sleep(ms / 1000)
            return ms
        return fn

    items = [WorkItem.create({"i": i}, 1) for i in range(48)]
    stages = [("rollout", sleeper(8), 2), ("verify", sleeper(4), 2), ("train", sleeper(8), 1)]
    t0 = time.perf_counter()
    synchronous(items, stages)
    sync_s = time.perf_counter() - t0
    p = Pipeline(policy_version=1, queue_size=8)
    t0 = time.perf_counter()
    p.run(items, stages)
    pipe_s = time.perf_counter() - t0

    # real work: subprocess rollout, CPU verify, CPU train-like reduction
    def real_rollout(item):
        subprocess.run([sys.executable, "-c", "pass"], capture_output=True)
        return item.payload["i"]

    def real_verify(item):
        data = b"x" * (1 << 18)
        return hash(data + bytes([item.payload["i"] % 251]))

    def real_train(item):
        return sum(i * i for i in range(40000)) + item.payload["i"]

    ritems = [WorkItem.create({"i": i}, 1) for i in range(32)]
    rstages = [("rollout", real_rollout, 2), ("verify", real_verify, 2), ("train", real_train, 1)]
    t0 = time.perf_counter()
    synchronous(ritems, rstages)
    rsync = time.perf_counter() - t0
    p2 = Pipeline(policy_version=1, queue_size=6)
    t0 = time.perf_counter()
    p2.run(ritems, rstages)
    rpipe = time.perf_counter() - t0
    return {
        "sim_fcfs": fcfs.as_dict(), "sim_affinity": aff.as_dict(),
        "synthetic_sync_s": sync_s, "synthetic_pipeline_s": pipe_s,
        "synthetic_speedup": sync_s / pipe_s,
        "real_sync_s": rsync, "real_pipeline_s": rpipe,
        "real_speedup": rsync / rpipe,
        "pipeline_metrics": p2.summary(),
    }


def engine_section():
    p = OUT / "engine_summary.json"
    if not p.exists():
        return {"missing": str(p)}
    return json.loads(p.read_text())


def main():
    out = {}
    print("env...", flush=True)
    out["env"] = env_section()
    print("training...", flush=True)
    out["training"] = training_section()
    print("schedule...", flush=True)
    out["schedule"] = schedule_section()
    print("engine...", flush=True)
    out["engine"] = engine_section()
    print("model...", flush=True)
    try:
        model = LocalModel()
        out["model"] = model_section(model)
        model.close()
    except Exception as e:
        out["model"] = {"unavailable": repr(e)}
    (OUT / "ablations.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({
        "env": {k: v for k, v in out["env"].items() if k != "backends"},
        "training": {k: v for k, v in out["training"].items() if k != "gradient_equivalence"},
        "schedule": {k: out["schedule"][k] for k in ("synthetic_speedup", "real_speedup")},
        "model": {k: out["model"][k]["total_computed_tokens"] for k in ("sliding", "append", "compact")} if "sliding" in out["model"] else out["model"],
        "batched_speedup": out["model"].get("batched", {}).get("speedup"),
    }, indent=1))


if __name__ == "__main__":
    main()
