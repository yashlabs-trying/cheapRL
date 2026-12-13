"""PHASE 5 COPY (production cache after the security repair; Phase 4 original kept unchanged in
scripts/qualification/). Extra cases at the end of main(). Adversarial correctness tests for cheapRL's execution-result cache (repaired 20377fb ReuseCache) and an
independent content-addressed SQLite cache written for this qualification (IndependentCache).

Each test: run once (miss), mutate one aspect of the environment, run again. If the program's true output changed
but the cache returned the old one, that is a FALSE HIT (incorrect reuse). If nothing relevant changed but it
re-executed, that is a false miss (lost efficiency). Everything runs in temp directories.
Raw: results/qualification/cache_adversarial.json
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cheaprl.artifacts.cache import ReuseCache  # noqa: E402
from cheaprl.artifacts.keys import Coverage, OpClass, build_dependency_set  # noqa: E402
from cheaprl.artifacts.store import ArtifactStore  # noqa: E402

PY = sys.executable
VENV_PY = str(ROOT.parent / "competitors" / ".venv-trl" / "Scripts" / "python.exe")
BASE_ENV = {**{k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH") if k in os.environ}, "PYTHONDONTWRITEBYTECODE": "1"}  # no stale .pyc


class IndependentCache:
    """Minimal independent design: key = sha256 over argv, resolved executable (path+size+mtime), cwd, the FULL
    environment, the full file tree (no ignore list), stdin and a verifier version; value stored in SQLite with
    its sha256 and verified on read; nondeterministic/side-effecting ops are declared by the caller and never
    cached; timeouts and crashes (rc<0 or 124) are never cached; writes are one transaction."""

    def __init__(self, path):
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS r(key TEXT PRIMARY KEY, rc INT, out BLOB, sha TEXT)")
        self.lock = threading.Lock()
        self.hits = self.misses = self.rejections = 0

    @staticmethod
    def _tree(cwd):
        h = hashlib.sha256()
        for p in sorted(Path(cwd).rglob("*")):
            if p.is_file():
                h.update(str(p.relative_to(cwd)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
        return h.hexdigest()

    def key(self, argv, cwd, env, stdin=b"", verifier="1"):
        exe = shutil.which(argv[0], path=env.get("PATH")) or argv[0]
        st = os.stat(exe) if os.path.exists(exe) else None
        parts = {"argv": argv, "exe": [exe, st.st_size if st else 0, st.st_mtime_ns if st else 0],
                 "cwd": str(Path(cwd).resolve()), "env": sorted(env.items()), "tree": self._tree(cwd),
                 "stdin": hashlib.sha256(stdin).hexdigest(), "verifier": verifier}
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def run(self, argv, cwd, env, *, deterministic=True, timeout=30, verifier="1"):
        k = self.key(argv, cwd, env, verifier=verifier) if deterministic else None
        if k:
            row = self.db.execute("SELECT rc,out,sha FROM r WHERE key=?", (k,)).fetchone()
            if row:
                if hashlib.sha256(row[1]).hexdigest() == row[2]:
                    self.hits += 1
                    return row[0], row[1].decode(), True
                self.rejections += 1
        self.misses += 1
        try:
            p = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, timeout=timeout)
            rc, out = p.returncode, p.stdout
        except subprocess.TimeoutExpired:
            return 124, "", False
        if k and rc >= 0 and rc != 124:
            with self.lock:
                self.db.execute("INSERT OR REPLACE INTO r VALUES(?,?,?,?)", (k, rc, out, hashlib.sha256(out).hexdigest()))
        return rc, out.decode(), False


def cheap_run(cache, ws, argv, env, *, method="test", op_class=OpClass.READ_ONLY, env_names=("PYTHONHASHSEED",)):
    dep = build_dependency_set(op="t", op_class=op_class, coverage=Coverage.FULL_TREE, cwd=ws, argv=argv,
                               env_names=env_names, env=env)
    if method == "test":
        r = cache.test(dep, argv, cwd=ws, env=env, timeout=30)
    else:
        r = cache.run(dep, argv, cwd=ws, env=env, timeout=30, op_class=op_class)
    return r.returncode, r.stdout, r.cached


def truth(ws, argv, env):
    p = subprocess.run(argv, cwd=ws, env=env, capture_output=True, timeout=30)
    return p.returncode, p.stdout.decode()


def scenario(name, setup, mutate, argv_fn, *, env_fn=lambda e: e, env2_fn=None, method="test",
             op_class=OpClass.READ_ONLY, deterministic=True, expect_change=True):
    out = {}
    for impl in ("cheaprl", "independent"):
        base = Path(tempfile.mkdtemp(prefix="cqa-"))
        ws = base / "ws"; ws.mkdir()
        try:
            setup(base, ws)
            env1 = env_fn(dict(BASE_ENV))
            if impl == "cheaprl":
                store = ArtifactStore(base / "store", durable=False); c = ReuseCache(store)
                go = lambda argv, env: cheap_run(c, ws, argv, env, method=method, op_class=op_class)
            else:
                c = IndependentCache(base / "ind.sqlite")
                go = lambda argv, env: c.run(argv, str(ws), env, deterministic=deterministic)
            a1 = go(argv_fn(base, ws), env1)
            mutate(base, ws)
            env2 = (env2_fn or (lambda e: e))(dict(env1))
            argv2 = argv_fn(base, ws)
            a2 = go(argv2, env2)
            t = truth(ws, argv2, env2)
            false_hit = a2[2] and (a2[0], a2[1]) != t
            false_miss = (not a2[2]) and not expect_change and (a1[0], a1[1]) == t
            out[impl] = {"first": a1[:2], "second_cached": a2[2], "second": a2[:2], "truth": t,
                         "FALSE_HIT": false_hit, "false_miss": false_miss}
            if impl == "cheaprl":
                store.close()
        finally:
            shutil.rmtree(base, ignore_errors=True)
    print(name, {k: (v["second_cached"], v["FALSE_HIT"], v["false_miss"]) for k, v in out.items()}, flush=True)
    return out


def w(p, s):
    Path(p).parent.mkdir(parents=True, exist_ok=True); Path(p).write_text(s)


def main():
    R = {}
    prog = "import sys,os\nprint(open('data.txt').read().strip())"
    argv_default = lambda b, ws: [PY, "prog.py"]
    std = lambda b, ws: (w(ws / "prog.py", prog), w(ws / "data.txt", "v1"))
    noop = lambda b, ws: None
    R["unchanged_rerun"] = scenario("unchanged_rerun", std, noop, argv_default, expect_change=False)
    R["modified_input_file"] = scenario("modified_input_file", std, lambda b, ws: w(ws / "data.txt", "v2"), argv_default)
    R["modified_args"] = scenario("modified_args", lambda b, ws: w(ws / "prog.py", "import sys\nprint(sys.argv[1:])"),
                                  noop, lambda b, ws: [PY, "prog.py", str(len(list(ws.iterdir())))])
    # dependency outside the workspace (e.g. a shared helper / site-packages module)
    dep_setup = lambda b, ws: (w(b / "lib" / "helper.py", "V=1"), w(ws / "prog.py", f"import sys; sys.path.insert(0, r'{b / 'lib'}')\nimport helper; print(helper.V)"))
    R["dependency_outside_tree"] = scenario("dependency_outside_tree", dep_setup, lambda b, ws: w(b / "lib" / "helper.py", "V=2"), argv_default)
    # dependency inside an ignored directory (.venv / node_modules are excluded from the tree hash)
    R["dependency_in_ignored_dir"] = scenario(
        "dependency_in_ignored_dir",
        lambda b, ws: (w(ws / ".venv" / "helper.py", "V=1"), w(ws / "prog.py", "import sys; sys.path.insert(0, '.venv')\nimport helper; print(helper.V)")),
        lambda b, ws: w(ws / ".venv" / "helper.py", "V=2"), argv_default)
    # environment variable that is not declared in env_names
    R["undeclared_env_var"] = scenario("undeclared_env_var", lambda b, ws: w(ws / "prog.py", "import os; print(os.environ.get('MODE','a'))"),
                                       noop, argv_default, env_fn=lambda e: {**e, "MODE": "a"}, env2_fn=lambda e: {**e, "MODE": "b"})
    # interpreter changes behind a bare command name (PATH points at a different python)
    interp = lambda b, ws: w(ws / "prog.py", "import sys; print(sys.prefix)")
    R["interpreter_change_via_PATH"] = scenario(
        "interpreter_change_via_PATH", interp, noop, lambda b, ws: ["python", "prog.py"],
        env_fn=lambda e: {**e, "PATH": str(Path(PY).parent) + os.pathsep + e["PATH"]},
        env2_fn=lambda e: {**e, "PATH": str(Path(VENV_PY).parent) + os.pathsep + e["PATH"]})
    # verifier version: verifier file inside the tree changes
    R["verifier_inside_tree_changed"] = scenario("verifier_inside_tree_changed", lambda b, ws: (w(ws / "prog.py", "import verify; print(verify.check())"), w(ws / "verify.py", "def check(): return 'v1'")),
                                                 lambda b, ws: w(ws / "verify.py", "def check(): return 'v2'"), argv_default)
    # nondeterministic command
    R["nondeterministic_cmd_declared_readonly"] = scenario("nondeterministic_cmd_declared_readonly", lambda b, ws: w(ws / "prog.py", "import time; print(time.time_ns())"),
                                                           noop, argv_default)
    R["nondeterministic_cmd_declared_nondet"] = scenario("nondeterministic_cmd_declared_nondet", lambda b, ws: w(ws / "prog.py", "import time; print(time.time_ns())"),
                                                         noop, argv_default, method="run", op_class=OpClass.NONDETERMINISTIC, deterministic=False)
    # side effects: command creates a file; on a cache hit the side effect is skipped
    se = {}
    for impl in ("cheaprl",):
        base = Path(tempfile.mkdtemp(prefix="cqa-")); ws = base / "ws"; ws.mkdir()
        w(base / "prog.py", "open('side.txt','a').write('x'); print('done')")
        store = ArtifactStore(base / "store", durable=False); c = ReuseCache(store)
        dep = build_dependency_set(op="t", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE, cwd=ws, argv=[PY, str(base / "prog.py")])
        c.test(dep, [PY, str(base / "prog.py")], cwd=ws, env=BASE_ENV)
        (ws / "side.txt").unlink()
        dep2 = build_dependency_set(op="t", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE, cwd=ws, argv=[PY, str(base / "prog.py")])
        r2 = c.test(dep2, [PY, str(base / "prog.py")], cwd=ws, env=BASE_ENV)
        se[impl] = {"second_cached": r2.cached, "side_effect_reproduced": (ws / "side.txt").exists()}
        store.close(); shutil.rmtree(base, ignore_errors=True)
    R["side_effect_skipped_on_hit"] = se
    print("side_effect", se)
    # timeout result caching
    to = {}
    base = Path(tempfile.mkdtemp(prefix="cqa-")); ws = base / "ws"; ws.mkdir()
    w(ws / "prog.py", "import time,os\nif not os.path.exists('../fast'): time.sleep(5)\nprint('ok')")
    store = ArtifactStore(base / "store", durable=False); c = ReuseCache(store)
    dep = build_dependency_set(op="t", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE, cwd=ws, argv=[PY, "prog.py"])
    r1 = c.test(dep, [PY, "prog.py"], cwd=ws, env=BASE_ENV, timeout=1)
    (base / "fast").write_text("1")
    r2 = c.test(dep, [PY, "prog.py"], cwd=ws, env=BASE_ENV, timeout=1)
    to = {"first_rc": r1.returncode, "second_rc": r2.returncode, "second_cached": r2.cached, "transient_timeout_reused": r2.cached and r2.returncode == 124}
    store.close(); shutil.rmtree(base, ignore_errors=True)
    R["timeout_result_cached"] = to
    print("timeout", to)
    # corruption + interrupted write
    cor = {}
    base = Path(tempfile.mkdtemp(prefix="cqa-")); ws = base / "ws"; ws.mkdir()
    std(base, ws)
    store = ArtifactStore(base / "store", durable=False); c = ReuseCache(store)
    dep = build_dependency_set(op="t", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE, cwd=ws, argv=[PY, "prog.py"])
    c.test(dep, [PY, "prog.py"], cwd=ws, env=BASE_ENV)
    blobs = [p for p in (base / "store").rglob("*") if p.is_file() and p.suffix == "" and len(p.name) > 40]
    for p in blobs:
        b = bytearray(p.read_bytes()); b[0:1] = b"Z" if b[:1] != b"Z" else b"Y"; p.write_bytes(bytes(b))
    r = c.test(dep, [PY, "prog.py"], cwd=ws, env=BASE_ENV)
    cor["bitflip_all_blobs"] = {"blobs": len(blobs), "second_cached": r.cached, "stdout_ok": r.stdout.strip() == "v1",
                                "integrity_rejections": c.stats.integrity_rejections}
    for p in blobs:
        p.write_bytes(p.read_bytes()[: len(p.read_bytes()) // 2])  # truncated (interrupted) write
    r = c.test(dep, [PY, "prog.py"], cwd=ws, env=BASE_ENV)
    cor["truncated_blobs"] = {"second_cached": r.cached, "stdout_ok": r.stdout.strip() == "v1"}
    store.close(); shutil.rmtree(base, ignore_errors=True)
    R["corruption"] = cor
    print("corruption", cor)
    # concurrency: 8 threads x 6 runs on 3 distinct programs sharing one cache
    base = Path(tempfile.mkdtemp(prefix="cqa-"))
    store = ArtifactStore(base / "store", durable=False); c = ReuseCache(store)
    wss = []
    for i in range(3):
        ws = base / f"ws{i}"; ws.mkdir(); w(ws / "prog.py", f"print({i}*7)"); wss.append(ws)
    errs, wrong = [], []

    def worker(k):
        for j in range(6):
            i = (k + j) % 3
            try:
                d = build_dependency_set(op="t", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE, cwd=wss[i], argv=[PY, "prog.py"])
                r = c.test(d, [PY, "prog.py"], cwd=wss[i], env=BASE_ENV)
                if r.stdout.strip() != str(i * 7):
                    wrong.append((i, r.stdout))
            except Exception as e:
                errs.append(repr(e))
    ths = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    [t.start() for t in ths]; [t.join() for t in ths]
    R["concurrency_threads"] = {"runs": 48, "errors": errs[:5], "n_errors": len(errs), "wrong_results": len(wrong),
                                "hits": c.stats.hits, "misses": c.stats.misses}
    print("concurrency", R["concurrency_threads"])
    store.close(); shutil.rmtree(base, ignore_errors=True)
    # key collision / canonicalization
    k = lambda argv, env: build_dependency_set(op="t", op_class=OpClass.READ_ONLY, coverage=Coverage.NONE, cwd=ROOT, argv=argv, env_names=list(env), env=env).key()
    R["key_canonicalization"] = {"argv_split_vs_joined_distinct": k(["a b"], {}) != k(["a", "b"], {}),
                                 "env_separator_injection_distinct": k([], {"A": "1,B=2"}) != k([], {"A": "1", "B": "2"})}
    print("canon", R["key_canonicalization"])
    # tar path traversal on build restore (F-01) - target is inside this test's temp dir only
    base = Path(tempfile.mkdtemp(prefix="cqa-")); ws = base / "a" / "ws"; ws.mkdir(parents=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        data = b"pwned"; ti = tarfile.TarInfo("../escaped.txt"); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    try:
        from cheaprl.artifacts.archive import safe_restore; safe_restore(buf.getvalue(), ws)
    except Exception:
        pass
    R["tar_path_traversal"] = {"wrote_outside_workspace": (base / "a" / "escaped.txt").exists()}
    print("tar", R["tar_path_traversal"])
    shutil.rmtree(base, ignore_errors=True)

    # ---- Phase 5 additions ----
    # a package installed into .venv (new file, pip-style) and node_modules edit: both must invalidate
    R["venv_new_package"] = scenario("venv_new_package",
        lambda b, ws: (w(ws / ".venv" / "lib" / "keep.py", ""), w(ws / "prog.py", "import sys; sys.path.insert(0, '.venv/lib')\ntry:\n    import newpkg; print('has', newpkg.V)\nexcept ImportError: print('none')")),
        lambda b, ws: w(ws / ".venv" / "lib" / "newpkg.py", "V=1"), argv_default)
    R["node_modules_edit"] = scenario("node_modules_edit",
        lambda b, ws: (w(ws / "node_modules" / "m.txt", "a"), w(ws / "prog.py", "print(open('node_modules/m.txt').read())")),
        lambda b, ws: (time.sleep(0.05), w(ws / "node_modules" / "m.txt", "b")), argv_default)
    # MemoryError (resource failure) must not be stored
    base = Path(tempfile.mkdtemp(prefix="cqa-")); ws = base / "ws"; ws.mkdir()
    w(ws / "prog.py", "import os\nif not os.path.exists('../ok'): raise MemoryError\nprint('fine')")
    store = ArtifactStore(base / "store", durable=False); c = ReuseCache(store)
    dep = build_dependency_set(op="t", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE, cwd=ws, argv=[PY, "prog.py"])
    r1 = c.test(dep, [PY, "prog.py"], cwd=ws, env=BASE_ENV); (base / "ok").write_text("1")
    r2 = c.test(dep, [PY, "prog.py"], cwd=ws, env=BASE_ENV)
    R["memoryerror_not_cached"] = {"first_rc": r1.returncode, "second_cached": r2.cached, "second_stdout": r2.stdout.strip(),
                                   "transient_not_stored": c.stats.transient_not_stored}
    store.close(); shutil.rmtree(base, ignore_errors=True)
    # stale DependencySet: built before the workspace changed; the cache must key on the live tree
    base = Path(tempfile.mkdtemp(prefix="cqa-")); ws = base / "ws"; ws.mkdir(); std(base, ws)
    store = ArtifactStore(base / "store", durable=False); c = ReuseCache(store)
    dep = build_dependency_set(op="t", op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE, cwd=ws, argv=[PY, "prog.py"])
    c.test(dep, [PY, "prog.py"], cwd=ws, env=BASE_ENV); w(ws / "data.txt", "v2")
    r = c.test(dep, [PY, "prog.py"], cwd=ws, env=BASE_ENV)
    R["stale_dependency_set"] = {"second_cached": r.cached, "stdout": r.stdout.strip(), "FALSE_HIT": r.cached and r.stdout.strip() != "v2"}
    store.close(); shutil.rmtree(base, ignore_errors=True)
    # F-20: DECLARED coverage without audit must not be reused through test()
    base = Path(tempfile.mkdtemp(prefix="cqa-")); ws = base / "ws"; ws.mkdir(); std(base, ws)
    store = ArtifactStore(base / "store", durable=False); c = ReuseCache(store)
    dep = build_dependency_set(op="t", op_class=OpClass.READ_ONLY, coverage=Coverage.DECLARED, cwd=ws, argv=[PY, "prog.py"], declared_files=["prog.py"])
    c.test(dep, [PY, "prog.py"], cwd=ws, env=BASE_ENV, coverage=Coverage.DECLARED)
    r = c.test(dep, [PY, "prog.py"], cwd=ws, env=BASE_ENV, coverage=Coverage.DECLARED)
    R["declared_unaudited_via_test"] = {"second_cached": r.cached, "refused": c.stats.refused, "bypass": r.cached}
    store.close(); shutil.rmtree(base, ignore_errors=True)
    # concurrency across PROCESSES sharing one store (each process its own connection)
    base = Path(tempfile.mkdtemp(prefix="cqa-")); ws = base / "ws"; ws.mkdir(); w(ws / "prog.py", "print(42)")
    code = ("import sys; sys.path.insert(0, %r)\nfrom cheaprl.artifacts import *\nfrom pathlib import Path\n"
            "s=ArtifactStore(%r, durable=False); c=ReuseCache(s); bad=0\n"
            "for i in range(5):\n    d=build_dependency_set(op='t', op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE, cwd=%r, argv=[%r,'prog.py'])\n"
            "    r=c.test(d,[%r,'prog.py'],cwd=%r)\n    bad+= r.stdout.strip()!='42'\nprint('BAD',bad,'HITS',c.stats.hits)") % (str(ROOT), str(base / "store"), str(ws), PY, PY, str(ws))
    procs = [subprocess.Popen([PY, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(4)]
    outs = [p.communicate(timeout=300) for p in procs]
    R["concurrency_processes"] = {"rcs": [p.returncode for p in procs], "outs": [o[0].strip() for o in outs],
                                  "errors": [o[1][-300:] for o in outs if o[1].strip()]}
    shutil.rmtree(base, ignore_errors=True)
    print("p5 extra", {k: R[k] for k in ("memoryerror_not_cached", "stale_dependency_set", "declared_unaudited_via_test", "concurrency_processes")})
    # expiry
    R["expiry"] = {"ttl_supported": False, "note": "no TTL in either design; entries live until key change or eviction"}
    summary = {"false_hits": {impl: [n for n, v in R.items() if isinstance(v, dict) and ((impl in v and isinstance(v[impl], dict) and v[impl].get("FALSE_HIT")) or (impl == "cheaprl" and v.get("FALSE_HIT")))]
                              for impl in ("cheaprl", "independent")}}
    R["summary"] = summary
    print("SUMMARY", summary)
    out = ROOT / "results" / "phase5" / "cache_adversarial_p5.json"
    out.write_text(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
