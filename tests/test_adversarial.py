import json
import os
import sys
from pathlib import Path

import pytest
import torch

from cheaprl.artifacts import (
    ArtifactCorrupt,
    ArtifactStore,
    Coverage,
    OpClass,
    ReuseCache,
    build_dependency_set,
)
from cheaprl.environments import EnvironmentError, FsEnv
from cheaprl.training.grpo import Group, Sample, validate_group


def test_corrupted_tool_result_is_a_miss_not_poison(tmp_path):
    s = ArtifactStore(tmp_path / "art")
    c = ReuseCache(s)
    ws = tmp_path / "ws"
    ws.mkdir()
    argv = [sys.executable, "-c", "print('good')"]
    dep = build_dependency_set(op="echo", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE,
                               cwd=ws, argv=argv)
    r1 = c.run(dep, argv, cwd=ws, op_class=OpClass.READ_ONLY)
    assert not r1.cached and r1.stdout.strip() == "good"
    row = c._db.execute("SELECT artifact FROM tool_cache").fetchone()
    meta = json.loads(s.get(row[0]))
    s.path_for(meta["stdout"]).write_bytes(b"poison")
    r2 = c.run(dep, argv, cwd=ws, op_class=OpClass.READ_ONLY)
    assert not r2.cached and r2.stdout.strip() == "good"
    assert c.stats.integrity_rejections >= 1
    s.close()


def test_corrupted_test_result_is_a_miss(tmp_path):
    s = ArtifactStore(tmp_path / "art")
    c = ReuseCache(s)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "mod.py").write_text("X = 1\n")
    argv = [sys.executable, "-c", "import mod; print(mod.X)"]
    dep = build_dependency_set(op="t", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE, cwd=ws, argv=argv)
    r1 = c.test(dep, argv, cwd=ws)
    assert not r1.cached
    row = c._db.execute("SELECT artifact FROM test_cache").fetchone()
    meta = json.loads(s.get(row[0]))
    s.path_for(meta["stdout"]).write_bytes(b"PASS")
    r2 = c.test(dep, argv, cwd=ws)
    assert not r2.cached
    assert r2.stdout.strip() == "1"
    s.close()


def test_cache_poisoning_partial_artifact_write_is_invisible(tmp_path):
    s = ArtifactStore(tmp_path / "art")
    # simulate a crash: temp file left behind, no metadata row
    d = s.put(b"real")
    tmp = s.blob_dir / "aa" / "bb" / ".tmp-crash"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(b"partial")
    assert s.get(d) == b"real"
    assert not any(p.name.startswith(".tmp") for p in (s.blob_dir).rglob("*") if p.name == d)


def test_experiment_cache_separates_measured_and_simulated(tmp_path):
    s = ArtifactStore(tmp_path / "art")
    c = ReuseCache(s)
    fp = {"gpu": "none", "cpu": "i5", "batch": 1}
    assert c.record_experiment(fp, {"latency": 1.0}, source="measured")
    assert not c.record_experiment(fp, {"latency": 5.0}, source="measured")
    rec = c.get_experiment(fp)
    assert rec["source"] == "measured" and rec["record"]["latency"] == 1.0
    assert c.record_experiment(fp, {"latency": 9.0}, source="simulated") is True
    assert c.record_experiment(fp, {"latency": 9.0}, source="simulated") is False
    assert c.get_experiment(fp, source="simulated")["record"]["latency"] == 9.0
    s.close()


def test_grpo_rejects_stale_policy_mix():
    g = Group((1, 2), [Sample((3,), 1.0, policy_version=1), Sample((4,), 0.0, policy_version=2)])
    with pytest.raises(ValueError):
        validate_group(g, 2)
    g2 = Group((1, 2), [Sample((3,), 1.0, policy_version=3), Sample((4,), 0.0, policy_version=3)])
    validate_group(g2, 3)


def test_unsafe_snapshot_paths_are_rejected(tmp_path):
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        data = b"evil"
        ti = tarfile.TarInfo("../outside.txt")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    with pytest.raises(EnvironmentError):
        FsEnv.restore(buf.getvalue(), tmp_path / "dest")
    assert not (tmp_path / "outside.txt").exists()


def test_nondeterministic_command_never_reused(tmp_path):
    s = ArtifactStore(tmp_path / "art")
    c = ReuseCache(s)
    ws = tmp_path / "ws"
    ws.mkdir()
    argv = [sys.executable, "-c", "import random;print(random.random())"]
    dep = build_dependency_set(op="rand", op_class=OpClass.NONDETERMINISTIC,
                               coverage=Coverage.FULL_TREE, cwd=ws, argv=argv)
    a = c.run(dep, argv, cwd=ws, op_class=OpClass.NONDETERMINISTIC)
    b = c.run(dep, argv, cwd=ws, op_class=OpClass.NONDETERMINISTIC)
    assert not a.cached and not b.cached
    s.close()
