"""Phase 5 regressions: archive restore (F-01/F-02), runtime + environment identity (F-03/F-21), SQLite concurrency
(F-18), transient failures (F-19), the single reuse gate (F-20), side-effect detection, and the sandbox refusal."""
import io
import os
import sys
import tarfile
import threading

import pytest

from cheaprl.artifacts import (ArtifactStore, Coverage, OpClass, ReuseCache, build_dependency_set, hash_tree,
                               is_transient)
from cheaprl.artifacts.archive import ArchiveRejected, pack, safe_restore

PY = sys.executable


def _tar(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, kind, data in members:
            ti = tarfile.TarInfo(name)
            if kind == "file":
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            else:
                ti.type = tarfile.SYMTYPE if kind == "sym" else tarfile.LNKTYPE
                ti.linkname = data
                tf.addfile(ti)
    return buf.getvalue()


@pytest.mark.parametrize("members", [
    [("../x.txt", "file", b"x")], [("/abs.txt", "file", b"x")], [("C:/d.txt", "file", b"x")],
    [("a/../../x.txt", "file", b"x")], [("..\\x.txt", "file", b"x")], [("l", "sym", "/")], [("h", "hard", "../x")],
    [("ok.txt", "file", b"new"), ("../x.txt", "file", b"x")],
])
def test_malicious_archive_rejected_and_workspace_untouched(tmp_path, members):
    ws = tmp_path / "a" / "ws"
    ws.mkdir(parents=True)
    (ws / "ok.txt").write_text("old")
    with pytest.raises(ArchiveRejected):
        safe_restore(_tar(members), ws)
    assert (ws / "ok.txt").read_text() == "old"
    assert not list(tmp_path.rglob("x.txt")) and not [p for p in ws.iterdir() if p.name.startswith(".cheaprl")]


def test_restore_never_replaces_a_directory(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "keep").write_text("k")
    with pytest.raises(ArchiveRejected):
        safe_restore(_tar([("d", "file", b"x")]), tmp_path)
    assert (tmp_path / "d" / "keep").exists()


def test_restore_rolls_back_on_midway_failure(tmp_path, monkeypatch):
    import cheaprl.artifacts.archive as arc
    (tmp_path / "a.txt").write_text("old")
    real = os.replace

    def flaky(src, dst):
        if str(dst).endswith("c.txt"):
            raise OSError("injected")
        return real(src, dst)
    monkeypatch.setattr(arc.os, "replace", flaky)
    with pytest.raises(OSError):
        safe_restore(_tar([("a.txt", "file", b"new"), ("b.txt", "file", b"new"), ("c.txt", "file", b"new")]), tmp_path)
    assert (tmp_path / "a.txt").read_text() == "old" and not (tmp_path / "b.txt").exists()


def test_pack_restore_roundtrip(tmp_path):
    src = tmp_path / "src"
    (src / "d").mkdir(parents=True)
    (src / "d" / "f.txt").write_text("hello")
    dst = tmp_path / "dst"
    assert safe_restore(pack(src, ["d"]), dst) == ["d/f.txt"]
    assert (dst / "d" / "f.txt").read_text() == "hello"


def _cache(tmp_path):
    s = ArtifactStore(tmp_path / "store", durable=False)
    return s, ReuseCache(s)


def _run(c, ws, code, env=None, **kw):
    (ws / "p.py").write_text(code) if not (ws / "p.py").exists() else None
    argv = [PY, "p.py"]
    dep = build_dependency_set(op="t", op_class=OpClass.READ_ONLY, coverage=kw.get("coverage", Coverage.FULL_TREE),
                               cwd=ws, argv=argv, declared_files=kw.get("declared"))
    return c.test(dep, argv, cwd=ws, env=env, **{k: v for k, v in kw.items() if k != "declared"})


def test_undeclared_env_var_and_venv_change_invalidate(tmp_path):
    s, c = _cache(tmp_path)
    ws = tmp_path / "ws"
    (ws / ".venv").mkdir(parents=True)
    (ws / ".venv" / "h.py").write_text("V=1")
    (ws / "p.py").write_text("import os,sys; sys.path.insert(0,'.venv'); import h; print(os.environ.get('MODE'), h.V)")
    env = {**os.environ, "MODE": "a", "PYTHONDONTWRITEBYTECODE": "1"}
    assert _run(c, ws, "", env).stdout.split() == ["a", "1"]
    assert _run(c, ws, "", env).cached
    r = _run(c, ws, "", {**env, "MODE": "b"})
    assert not r.cached and r.stdout.split() == ["b", "1"]
    (ws / ".venv" / "h.py").write_text("V=22")
    r = _run(c, ws, "", env)
    assert not r.cached and r.stdout.split() == ["a", "22"]
    s.close()


def test_transient_failures_are_not_cached(tmp_path):
    assert is_transient(124, b"") and is_transient(-9, b"") and is_transient(0xC0000005, b"")
    assert is_transient(1, b"Traceback...\nMemoryError") and not is_transient(1, b"AssertionError")
    s, c = _cache(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    code = "import os,time\nif not os.path.exists('../ok'): time.sleep(5)\nprint('ok')"
    assert _run(c, ws, code, timeout=1).returncode == 124
    (tmp_path / "ok").write_text("1")
    r = _run(c, ws, code, timeout=30)
    assert not r.cached and r.stdout.strip() == "ok"
    s.close()


def test_side_effects_are_never_stored(tmp_path):
    s, c = _cache(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    code = "open('side.txt','a').write('x'); print('done')"
    _run(c, ws, code)
    (ws / "side.txt").unlink()
    r = _run(c, ws, code)
    assert not r.cached and (ws / "side.txt").exists() and c.stats.side_effects_not_stored == 2
    s.close()


def test_declared_coverage_needs_audit_in_every_entry_point(tmp_path):
    s, c = _cache(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    for _ in range(2):
        r = _run(c, ws, "print(1)", coverage=Coverage.DECLARED, declared=["p.py"])
    assert not r.cached and c.stats.refused == 2
    for _ in range(2):
        r = _run(c, ws, "print(1)", coverage=Coverage.DECLARED, declared=["p.py"], audited=True)
    assert r.cached
    s.close()


def test_stale_dependency_set_cannot_hit(tmp_path):
    s, c = _cache(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "d.txt").write_text("v1")
    (ws / "p.py").write_text("print(open('d.txt').read())")
    argv = [PY, "p.py"]
    dep = build_dependency_set(op="t", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE, cwd=ws, argv=argv)
    c.test(dep, argv, cwd=ws)
    (ws / "d.txt").write_text("v2")
    r = c.test(dep, argv, cwd=ws)
    assert not r.cached and r.stdout.strip() == "v2"
    s.close()


def test_threads_share_one_cache_without_errors(tmp_path):
    s, c = _cache(tmp_path)
    wss = []
    for i in range(3):
        ws = tmp_path / f"w{i}"
        ws.mkdir()
        (ws / "p.py").write_text(f"print({i})")
        wss.append(ws)
    errs, wrong = [], []

    def work(k):
        for j in range(4):
            i = (k + j) % 3
            try:
                if _run(c, wss[i], "").stdout.strip() != str(i):
                    wrong.append(i)
            except Exception as e:  # noqa: BLE001
                errs.append(repr(e))
    ts = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and not wrong
    s.close()


def test_dependency_dirs_are_fingerprinted_not_ignored(tmp_path):
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "m.js").write_text("a")
    h = hash_tree(tmp_path)
    (tmp_path / "node_modules" / "n.js").write_text("b")
    assert hash_tree(tmp_path) != h


def test_sandbox_refuses_without_isolation():
    from cheaprl.environments.sandbox import Sandbox, SandboxUnavailable
    sb = Sandbox()
    sb.mode = None
    with pytest.raises(SandboxUnavailable):
        sb.run({"a.py": "print(1)"}, ["python3", "a.py"])
