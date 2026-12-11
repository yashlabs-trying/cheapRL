import json
import os
import sys
import time
from pathlib import Path

import pytest

from cheaprl.artifacts import (
    ArtifactCorrupt,
    ArtifactMissing,
    ArtifactStore,
    Coverage,
    OpClass,
    ReuseCache,
    build_dependency_set,
    cacheable,
    hash_files,
    hash_tree,
)
from cheaprl.trajectory import ModelIdentity, TrajectoryTree


def store(tmp_path):
    return ArtifactStore(tmp_path / "art")


def test_store_roundtrip_and_refcount(tmp_path):
    s = store(tmp_path)
    d = s.put(b"hello", meta={"k": 1}, refcount=0)
    assert s.get(d) == b"hello"
    assert s.info(d).size == 5
    s.ref(d, 2)
    assert s.info(d).refcount == 2
    s.unref(d, 2)
    assert s.info(d).refcount == 0
    assert s.collect_garbage() == 1
    assert not s.has(d)
    with pytest.raises(ArtifactMissing):
        s.get(d)
    s.close()


def test_store_detects_corruption(tmp_path):
    s = store(tmp_path)
    d = s.put(b"payload")
    p = s.path_for(d)
    p.write_bytes(b"tampered")
    assert s.verify(d) is False
    with pytest.raises(ArtifactCorrupt):
        s.get(d, verify=True)
    s.close()


def test_store_budget_never_drops_referenced(tmp_path):
    s = ArtifactStore(tmp_path / "art", budget_bytes=10)
    d = s.put(b"x" * 8, refcount=1)
    with pytest.raises(Exception):
        s.put(b"y" * 8, refcount=1)
    s.unref(d)
    s.put(b"y" * 8, refcount=1)
    s.close()


def test_hash_tree_soundness(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n")
    h1 = hash_tree(root)
    (root / "b.py").write_text("y = 2\n")
    assert hash_tree(root) != h1
    h2 = hash_tree(root)
    assert hash_files({"a": root / "a.py"})["a"] != "MISSING"
    assert hash_files({"gone": root / "gone.py"})["gone"] == "MISSING"
    # ignored directories do not perturb the hash
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "junk").write_bytes(b"z")
    assert hash_tree(root) == h2


def test_cacheable_rules():
    assert cacheable(OpClass.PURE, Coverage.FULL_TREE)
    assert not cacheable(OpClass.MUTATING, Coverage.FULL_TREE)
    assert not cacheable(OpClass.EXTERNAL, Coverage.FULL_TREE)
    assert not cacheable(OpClass.READ_ONLY, Coverage.NONE)
    assert not cacheable(OpClass.PURE, Coverage.DECLARED)
    assert cacheable(OpClass.PURE, Coverage.DECLARED, audited=True)


def test_tool_cache_reuses_pure_and_refuses_mutating(tmp_path):
    s = store(tmp_path)
    c = ReuseCache(s)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "in.txt").write_text("1")
    argv = [sys.executable, "-c", "import pathlib;print(pathlib.Path('in.txt').read_text())"]
    dep = build_dependency_set(op="cat", op_class=OpClass.PURE, coverage=Coverage.FULL_TREE, cwd=ws, argv=argv)
    r1 = c.run(dep, argv, cwd=ws, op_class=OpClass.PURE, coverage=Coverage.FULL_TREE)
    assert r1.stdout.strip() == "1" and not r1.cached
    r2 = c.run(dep, argv, cwd=ws, op_class=OpClass.PURE, coverage=Coverage.FULL_TREE)
    assert r2.cached and r2.stdout == r1.stdout
    (ws / "in.txt").write_text("2")
    dep2 = build_dependency_set(op="cat", op_class=OpClass.PURE, coverage=Coverage.FULL_TREE, cwd=ws, argv=argv)
    r3 = c.run(dep2, argv, cwd=ws, op_class=OpClass.PURE, coverage=Coverage.FULL_TREE)
    assert not r3.cached and r3.stdout.strip() == "2"

    mut = build_dependency_set(op="touch", op_class=OpClass.MUTATING, coverage=Coverage.FULL_TREE, cwd=ws,
                               argv=[sys.executable, "-c", "1"])
    c.run(mut, [sys.executable, "-c", "1"], cwd=ws, op_class=OpClass.MUTATING)
    r4 = c.run(mut, [sys.executable, "-c", "1"], cwd=ws, op_class=OpClass.MUTATING)
    assert not r4.cached
    assert c.stats.refused == 2
    s.close()


def test_env_changes_invalidate(tmp_path, monkeypatch):
    s = store(tmp_path)
    c = ReuseCache(s)
    ws = tmp_path / "ws"
    ws.mkdir()
    argv = [sys.executable, "-c", "import os;print(os.environ.get('MODE',''))"]
    monkeypatch.setenv("MODE", "a")
    dep = build_dependency_set(op="echo", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE,
                               cwd=ws, argv=argv, env_names=["MODE"])
    r1 = c.run(dep, argv, cwd=ws, op_class=OpClass.READ_ONLY)
    monkeypatch.setenv("MODE", "b")
    dep2 = build_dependency_set(op="echo", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE,
                                cwd=ws, argv=argv, env_names=["MODE"])
    r2 = c.run(dep2, argv, cwd=ws, op_class=OpClass.READ_ONLY)
    assert not r2.cached and r2.stdout.strip() == "b"
    s.close()


def test_build_output_cache_restores_outputs(tmp_path):
    s = store(tmp_path)
    c = ReuseCache(s)
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "mod.py").write_text("x = 41\n")
    argv = [sys.executable, "-m", "py_compile", "mod.py"]
    dep = build_dependency_set(op="pycompile", op_class=OpClass.PURE, coverage=Coverage.FULL_TREE, cwd=ws, argv=argv)
    r1 = c.build(dep, argv, cwd=ws, outputs=["__pycache__"])
    assert r1.ok and not r1.cached
    pyc = list((ws / "__pycache__").glob("*.pyc"))
    assert pyc
    for p in pyc:
        p.unlink()
    (ws / "__pycache__").rmdir()
    r2 = c.build(dep, argv, cwd=ws, outputs=["__pycache__"])
    assert r2.cached and list((ws / "__pycache__").glob("*.pyc"))
    (ws / "mod.py").write_text("x = 42\n")
    dep2 = build_dependency_set(op="pycompile", op_class=OpClass.PURE, coverage=Coverage.FULL_TREE, cwd=ws, argv=argv)
    r3 = c.build(dep2, argv, cwd=ws, outputs=["__pycache__"])
    assert not r3.cached
    s.close()


def test_test_cache_conservative_and_declared(tmp_path):
    s = store(tmp_path)
    c = ReuseCache(s)
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "mod.py").write_text("OK = True\n")
    (ws / "unrelated.txt").write_text("a")
    argv = [sys.executable, "-c", "import mod;raise SystemExit(0 if mod.OK else 1)"]
    dep = build_dependency_set(op="test", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE, cwd=ws, argv=argv)
    r1 = c.test(dep, argv, cwd=ws)
    assert r1.ok and not r1.cached
    r2 = c.test(dep, argv, cwd=ws)
    assert r2.cached
    (ws / "unrelated.txt").write_text("b")
    dep2 = build_dependency_set(op="test", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE, cwd=ws, argv=argv)
    r3 = c.test(dep2, argv, cwd=ws)
    assert not r3.cached

    depd = build_dependency_set(op="test", op_class=OpClass.READ_ONLY, coverage=Coverage.DECLARED, cwd=ws,
                                argv=argv, declared_files=["mod.py"])
    c.test(depd, argv, cwd=ws, coverage=Coverage.DECLARED)
    (ws / "unrelated.txt").write_text("c")
    r4 = c.test(depd, argv, cwd=ws, coverage=Coverage.DECLARED)
    assert r4.cached
    (ws / "mod.py").write_text("OK = False\n")
    depd2 = build_dependency_set(op="test", op_class=OpClass.READ_ONLY, coverage=Coverage.DECLARED, cwd=ws,
                                 argv=argv, declared_files=["mod.py"])
    r5 = c.test(depd2, argv, cwd=ws, coverage=Coverage.DECLARED)
    assert not r5.cached and not r5.ok
    s.close()


def test_tree_branching_sharing_and_verify(tmp_path):
    s = store(tmp_path)
    t = TrajectoryTree(s, model=ModelIdentity("tiny", "r1"), nonce="n")
    root = t.create_root("task", tokens=[1, 2, 3], artifacts={"tree": b"repo"})
    a = t.fork(root.id, reason="strategy-A")
    b = t.fork(root.id, reason="strategy-B")
    a1 = t.append_transition(a.id, tokens=[10, 11], tool={"cmd": "make"}, artifacts={"build": b"obj"})
    b1 = t.append_transition(b.id, tokens=[20], tool={"cmd": "test"})
    assert a1.tokens == (1, 2, 3, 10, 11)
    assert b1.tokens == (1, 2, 3, 20)
    assert t.resolve_artifact(a1.id, "tree") == (root.local_artifacts[0].digest, b"repo")
    assert t.resolve_artifact(a1.id, "build")[1] == b"obj"
    with pytest.raises(ArtifactMissing):
        t.resolve_artifact(b1.id, "build")
    v = t.verify(strict_refcount=True)
    assert v["ok"], v
    st = t.stats()
    assert st.nodes == 5 and st.branches == 1
    assert st.shared_token_slots > 0
    assert st.shared_artifact_bytes >= len(b"repo")
    # releasing one branch must not disturb the other
    t.release(a1.id)
    assert t.verify(strict_refcount=True)["ok"]
    assert t.resolve_artifact(b1.id, "tree")[1] == b"repo"
    assert t.release(root.id) == 4  # releases root, a, b, b1
    assert t.verify(strict_refcount=True)["ok"]
    assert s.info(root.local_artifacts[0].digest).refcount == 0
    s.close()


def test_tree_snapshot_restore_and_invalidation(tmp_path):
    s = store(tmp_path)
    t = TrajectoryTree(s)
    root = t.create_root("t", tokens=[1])
    snap = t.snapshot(root.id, b"env-state")
    child = t.append_transition(root.id, tokens=[2])
    restored = t.restore(snap)
    assert restored.tokens == root.tokens and restored.parent_id == root.parent_id
    assert t.resolve_artifact(restored.id, f"__snapshot__{snap.payload_digest[:12]}")[1] == b"env-state"
    n = t.invalidate(root.id, reason="policy changed")
    assert n == 2  # root + child; the restored node is a sibling root
    assert not t.require(child.id).valid
    assert t.require(restored.id).valid
    # invalid nodes are excluded from prefix search
    assert t.find_prefix([1, 2]).id != child.id
    assert t.verify()["ok"]
    s.close()


def test_tree_determinism_and_persistence(tmp_path):
    s = store(tmp_path)
    t = TrajectoryTree(s, nonce="fixed")
    r = t.create_root("t", tokens=[1, 2])
    t.append_transition(r.id, tokens=[3], artifacts={"a": b"payload"})
    d = t.to_dict()
    t2 = TrajectoryTree.from_dict(s, d)
    assert {n.id for n in t2._nodes.values()} == {n.id for n in t._nodes.values()}
    assert t2.verify(strict_refcount=True)["ok"]
    s.close()


def test_tree_concurrent_forks(tmp_path):
    import threading
    s = store(tmp_path)
    t = TrajectoryTree(s)
    root = t.create_root("t", tokens=list(range(50)))
    ids, lock = [], threading.Lock()

    def worker(i):
        n = t.fork(root.id, reason=f"w{i}")
        n2 = t.append_transition(n.id, tokens=[i], artifacts={f"a{i}": bytes([i])})
        with lock:
            ids.append(n2.id)

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    assert len(set(ids)) == 16
    assert t.verify(strict_refcount=True)["ok"]
    assert t.stats().branches == 1
    s.close()


def test_tree_budget_rejects_overflow(tmp_path):
    s = store(tmp_path)
    t = TrajectoryTree(s, memory_budget_bytes=2000)
    r = t.create_root("t", tokens=[1])
    with pytest.raises(Exception):
        for i in range(100):
            t.append_transition(r.id, tokens=list(range(50)), artifacts={f"a{i}": b"x" * 100})
    s.close()
