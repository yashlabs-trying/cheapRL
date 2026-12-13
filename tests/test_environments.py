import os

import pytest

from cheaprl.environments import FsEnv, IsolationError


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
