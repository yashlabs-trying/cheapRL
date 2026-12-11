import os
import time
from pathlib import Path

import pytest

from cheaprl.environments import (
    ContainerEnv,
    FrozenEnvironment,
    FsEnv,
    IsolationError,
    MemoryEnv,
    backend_report,
)


def test_memory_branch_isolation_and_freeze():
    root = MemoryEnv({"a": 1})
    a = root.fork()
    b = root.fork()
    a.set("a", 2)
    b.set("b", 3)
    assert root.state() == {"a": 1}
    assert a.state() == {"a": 2}
    assert b.state() == {"a": 1, "b": 3}
    with pytest.raises(FrozenEnvironment):
        root.set("a", 9)


def test_memory_delete_masks_parent():
    root = MemoryEnv({"a": 1, "b": 2})
    child = root.fork()
    child.delete("a")
    assert child.get("a", "gone") == "gone"
    assert "a" not in child.state()
    assert root.state() == {"a": 1, "b": 2}


def test_memory_snapshot_restore_and_digest():
    root = MemoryEnv({"x": [1, 2]})
    snap = root.snapshot()
    root.set("x", [3])
    restored = MemoryEnv.restore(snap)
    assert restored.state() == {"x": [1, 2]}
    assert restored.digest() != root.digest()
    assert MemoryEnv.restore(snap).digest() == MemoryEnv.restore(snap).digest()


def test_memory_branch_latency():
    root = MemoryEnv({f"k{i}": i for i in range(1000)})
    t0 = time.perf_counter()
    kids = [root.fork() for _ in range(1000)]
    dt = (time.perf_counter() - t0) / 1000
    assert all(k.state() == root.state() for k in kids)
    assert dt < 0.001, f"mean fork latency {dt*1000:.3f} ms"


def test_fs_workspace_isolation_and_snapshot(tmp_path):
    ws = FsEnv(tmp_path / "a")
    ws.write("src/main.py", "print(1)\n")
    ws.write("data.txt", "x")
    snap = ws.snapshot()
    cap = ws.digest()
    branch = ws.clone(tmp_path / "b", strategy="copy")
    branch.write("src/main.py", "print(2)\n")
    assert ws.read("src/main.py") == b"print(1)\n"
    assert branch.read("src/main.py") == b"print(2)\n"
    assert ws.digest() == cap
    restored = FsEnv.restore(snap, tmp_path / "c")
    assert restored.digest() == cap
    assert restored.list() == ["data.txt", "src/main.py"]


def test_fs_hardlink_guard(tmp_path):
    ws = FsEnv(tmp_path / "a")
    ws.write("f.txt", "one")
    branch = ws.clone(tmp_path / "b", strategy="hardlink")
    assert branch.check_aliasing() == ["f.txt"]
    with pytest.raises(IsolationError):
        branch.run([os.sys.executable, "-c", "pass"])
    # the API's write breaks the link safely
    branch.write("f.txt", "two")
    assert branch.read("f.txt") == b"two"
    assert ws.read("f.txt") == b"one"
    assert branch.check_aliasing() == []
    branch.run([os.sys.executable, "-c", "pass"])


def test_fs_run_is_sandboxed_to_cwd(tmp_path):
    ws = FsEnv(tmp_path / "ws")
    ws.write("hello.txt", "hi")
    r = ws.run([os.sys.executable, "-c", "import pathlib;print(pathlib.Path('hello.txt').read_text())"])
    assert r.returncode == 0 and r.stdout.strip() == b"hi"
    r2 = ws.run([os.sys.executable, "-c", "import time;time.sleep(5)"], timeout=0.2)
    assert r2.returncode == 124


def test_backend_report_is_honest():
    rep = backend_report()
    assert rep["memory"]["available"] is True
    assert rep["filesystem"]["available"] is True
    assert "reason" in rep["docker"]
    for name in ("firecracker", "criu", "os4agent"):
        assert name in rep and "reason" in rep[name]
