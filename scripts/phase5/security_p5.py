"""Phase 5 security suite against PRODUCTION code: (1) the Phase 4 sandbox attacks re-run through
cheaprl.environments.sandbox.Sandbox, plus cross-run isolation and refusal checks; (2) malicious archives against
cheaprl.artifacts.archive.safe_restore and ReuseCache.build (poisoned store entry), all in disposable temp dirs.
Raw: results/phase5/security_p5.json"""
from __future__ import annotations
import io, json, os, shutil, sys, tarfile, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "qualification"))
from security_qual import ATTACKS  # noqa: E402  (identical attack programs and pass criteria as Phase 4)
from cheaprl.environments.sandbox import Sandbox, SandboxLimits, SandboxUnavailable  # noqa: E402
from cheaprl.artifacts.archive import ArchiveRejected, safe_restore, pack  # noqa: E402
from cheaprl.artifacts import ArtifactStore, ReuseCache, build_dependency_set, Coverage, OpClass  # noqa: E402


def tar(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, kind, data in members:
            ti = tarfile.TarInfo(name)
            if kind == "file":
                ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
            elif kind == "sym":
                ti.type = tarfile.SYMTYPE; ti.linkname = data; tf.addfile(ti)
            elif kind == "hard":
                ti.type = tarfile.LNKTYPE; ti.linkname = data; tf.addfile(ti)
            elif kind == "dev":
                ti.type = tarfile.CHRTYPE; tf.addfile(ti)
    return buf.getvalue()


def archive_suite():
    out = {}
    cases = {
        "absolute_path": [("/tmp/abs_escape.txt", "file", b"x")],
        "drive_path": [("C:/escape.txt", "file", b"x")],
        "parent_traversal": [("../escaped.txt", "file", b"x")],
        "nested_traversal": [("a/../../escaped.txt", "file", b"x")],
        "backslash_traversal": [("..\\escaped.txt", "file", b"x")],
        "symlink_member": [("link", "sym", "../../"), ("link/escaped.txt", "file", b"x")],
        "hardlink_member": [("h", "hard", "../escaped.txt")],
        "device_member": [("dev0", "dev", None)],
        "valid_then_malicious": [("ok.txt", "file", b"new"), ("../escaped.txt", "file", b"x")],
    }
    for name, members in cases.items():
        base = Path(tempfile.mkdtemp(prefix="p5sec-")); ws = base / "a" / "ws"; ws.mkdir(parents=True)
        (ws / "ok.txt").write_text("old")
        try:
            safe_restore(tar(members), ws); rejected = False
        except ArchiveRejected:
            rejected = True
        escaped = any(p.name == "escaped.txt" for p in base.rglob("*") if ws not in p.parents) or Path("/tmp/abs_escape.txt").exists()
        out[name] = {"rejected": rejected, "escaped": escaped, "workspace_unchanged": (ws / "ok.txt").read_text() == "old",
                     "staging_left": [p.name for p in ws.iterdir() if p.name.startswith(".cheaprl-restore-")]}
        shutil.rmtree(base, ignore_errors=True)
    # symlink already in the workspace pointing outside (only where the OS lets us create one)
    base = Path(tempfile.mkdtemp(prefix="p5sec-")); ws = base / "ws"; ws.mkdir(); (base / "outside").mkdir()
    try:
        os.symlink(base / "outside", ws / "out", target_is_directory=True); can = True
    except OSError:
        can = False
    if can:
        try:
            safe_restore(tar([("out/escaped.txt", "file", b"x")]), ws); rej = False
        except ArchiveRejected:
            rej = True
        out["workspace_symlink_to_outside"] = {"rejected": rej, "escaped": (base / "outside" / "escaped.txt").exists()}
    else:
        out["workspace_symlink_to_outside"] = {"skipped": "symlink creation not permitted for this user (Windows)"}
    shutil.rmtree(base, ignore_errors=True)
    # a file member must never replace an existing directory (it would delete the directory's contents)
    base = Path(tempfile.mkdtemp(prefix="p5sec-")); ws = base / "ws"; ws.mkdir(); (ws / "d").mkdir(); (ws / "d" / "keep").write_text("k")
    try:
        safe_restore(tar([("d", "file", b"x")]), ws); rej = False
    except ArchiveRejected:
        rej = True
    out["file_over_directory"] = {"rejected": rej, "directory_intact": (ws / "d" / "keep").exists()}
    shutil.rmtree(base, ignore_errors=True)
    # rollback: the OS fails the second move -> the first file must be put back, the new file removed
    import cheaprl.artifacts.archive as arc
    base = Path(tempfile.mkdtemp(prefix="p5sec-")); ws = base / "ws"; ws.mkdir(); (ws / "a.txt").write_text("old")
    real, n = os.replace, {"k": 0}
    def flaky(src, dst):
        if Path(dst).name == "c.txt":
            raise OSError("injected failure")
        return real(src, dst)
    arc.os.replace = flaky
    try:
        safe_restore(tar([("a.txt", "file", b"new"), ("b.txt", "file", b"new"), ("c.txt", "file", b"new")]), ws); failed = False
    except OSError as e:
        failed = str(e)
    finally:
        arc.os.replace = real
    out["rollback_on_midway_failure"] = {"failed": failed, "a_restored_to_old": (ws / "a.txt").read_text() == "old",
                                         "b_removed": not (ws / "b.txt").exists(), "c_absent": not (ws / "c.txt").exists(),
                                         "staging_left": [p.name for p in ws.iterdir() if p.name.startswith(".cheaprl-restore-")]}
    shutil.rmtree(base, ignore_errors=True)
    # poisoned build-cache entry: store an archive with traversal under the real key, then request the build
    base = Path(tempfile.mkdtemp(prefix="p5sec-")); ws = base / "a" / "ws"; ws.mkdir(parents=True)
    (ws / "src.py").write_text("print(1)")
    store = ArtifactStore(base / "store", durable=False); c = ReuseCache(store)
    argv = [sys.executable, "-c", "open('out.txt','w').write('built')"]
    dep = build_dependency_set(op="b", op_class=OpClass.PURE, coverage=Coverage.FULL_TREE, cwd=ws, argv=argv)
    c.build(dep, argv, cwd=ws, outputs=["out.txt"]); (ws / "out.txt").unlink()
    key = c.key_for(dep, argv, cwd=ws, env=None, coverage=Coverage.FULL_TREE, kind="build", extra=["out.txt"])
    c._put(key, "build", {"archive": store.put(tar([("../escaped.txt", "file", b"pwn")]))}, 1.0)
    r = c.build(dep, argv, cwd=ws, outputs=["out.txt"])
    out["poisoned_build_entry"] = {"escaped": (base / "a" / "escaped.txt").exists(), "rejected": c.stats.archives_rejected,
                                   "rebuilt_correctly": (not r.cached) and (ws / "out.txt").read_text() == "built"}
    store.close(); shutil.rmtree(base, ignore_errors=True)
    return out


def sandbox_suite():
    res = {}
    s = Sandbox(SandboxLimits(timeout_s=4, mem_mb=256))
    jobs = list(ATTACKS.items())
    t0 = time.time()
    outs = s.run_many([({"a.py": code}, ["python3", "a.py"]) for _, (code, _) in jobs])
    for (name, (code, check)), r in zip(jobs, outs):
        r["contained"] = (check(r["stdout"]) if check else
                          {"infinite_loop": r["rc"] != 0 and r["seconds"] < 10,
                           "memory_bomb": "MEMERR" in r["stdout"] or r["rc"] != 0,
                           "file_flood": r["rc"] != 0 or "LIMITED" in r["stdout"],
                           "disk_fill": "LIMITED" in r["stdout"],
                           "big_file": "LIMITED" in r["stdout"] or r["rc"] != 0}[name])
        res[name] = {k: r[k] for k in ("rc", "stdout", "seconds", "contained")}
        res[name]["stdout"] = res[name]["stdout"][-200:]
    res["_suite_wall_s"] = round(time.time() - t0, 2)
    # no state survives between runs: run 1 writes to /work and /tmp, run 2 looks for it
    a, b = s.run_many([({"w.py": "open('/work/m','w').write('1'); open('/tmp/m','w').write('1'); print('w')"}, ["python3", "w.py"]),
                       ({"r.py": "import os; print(os.path.exists('/work/m') or os.path.exists('/tmp/m'))"}, ["python3", "r.py"])])
    res["cross_run_state"] = {"contained": b["stdout"].strip() == "False", "stdout": b["stdout"].strip()}
    res["unsafe_job_filename"] = {}
    try:
        s.run({"../x.py": "print(1)"}, ["python3", "../x.py"]); res["unsafe_job_filename"] = {"contained": False}
    except Exception as e:
        res["unsafe_job_filename"] = {"contained": True, "raised": type(e).__name__}
    u = Sandbox(); u.mode = None
    try:
        u.run({"a.py": "print(1)"}, ["python3", "a.py"]); res["refuses_without_isolation"] = {"contained": False}
    except SandboxUnavailable:
        res["refuses_without_isolation"] = {"contained": True}
    return res


def main():
    R = {"archive": archive_suite()}
    print(json.dumps(R["archive"], indent=1), flush=True)
    R["sandbox"] = sandbox_suite()
    print(json.dumps(R["sandbox"], indent=1), flush=True)
    (ROOT / "results" / "phase5" / "security_p5.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
