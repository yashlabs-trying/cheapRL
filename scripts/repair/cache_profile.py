"""Problem 4: where does cache-mode time go on cheap vs expensive tasks?

Wraps the engine's primitives with timers (no logic change) and runs each
selected task in `independent` and `cache` modes, interleaved. Reports the
per-branch cost of every bookkeeping component and checks whether the build
cache's restored .pyc is ever used by the subsequent test run.

Usage: python cache_profile.py [n_cheap] [n_expensive]
"""
from __future__ import annotations

import collections
import functools
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from common import save
import cheaprl.artifacts.cache as cache_mod
import cheaprl.artifacts.keys as keys_mod
import cheaprl.artifacts.store as store_mod
import cheaprl.benchmarks.runner as runner
import cheaprl.environments.base as env_mod
from cheaprl.benchmarks.tasks import build_tasks

TIMES = collections.defaultdict(float)
COUNTS = collections.defaultdict(int)
_depth = {"n": 0}


def timed(name, fn):
    @functools.wraps(fn)
    def w(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            TIMES[name] += time.perf_counter() - t0
            COUNTS[name] += 1
    return w


def install():
    keys_mod.hash_tree = timed("hash_tree", keys_mod.hash_tree)
    runner.build_dependency_set = timed("build_dependency_set(incl hash)", runner.build_dependency_set)
    store_mod.ArtifactStore.put = timed("store.put(fsync+sqlite)", store_mod.ArtifactStore.put)
    store_mod.ArtifactStore.get = timed("store.get(verify)", store_mod.ArtifactStore.get)
    env_mod.FsEnv.clone = timed("fsenv.clone", env_mod.FsEnv.clone)
    env_mod.FsEnv.snapshot = timed("fsenv.snapshot", env_mod.FsEnv.snapshot)
    env_mod.FsEnv.restore = classmethod(timed("fsenv.restore", env_mod.FsEnv.restore.__func__))
    env_mod.FsEnv.digest = timed("fsenv.digest", env_mod.FsEnv.digest)
    runner.run_check = timed("run_check(subprocess)", runner.run_check)
    orig_run = subprocess.run

    def sp(argv, *a, **k):
        tag = "subprocess:py_compile" if "py_compile" in argv else "subprocess:check"
        t0 = time.perf_counter()
        try:
            return orig_run(argv, *a, **k)
        finally:
            TIMES[tag] += time.perf_counter() - t0
            COUNTS[tag] += 1
    cache_mod.subprocess.run = sp
    runner.subprocess.run = sp
    cache_mod.ReuseCache.test = timed("cache.test(total)", cache_mod.ReuseCache.test)
    cache_mod.ReuseCache.build = timed("cache.build(total)", cache_mod.ReuseCache.build)


def pyc_reuse_probe() -> dict:
    """Is a .pyc restored from another workspace used, or silently recompiled?"""
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        for d in (a, b):
            Path(d, "impl.py").write_text("def f():\n    return 1\n")
            time.sleep(1.1)  # distinct mtimes, as in the benchmark
        subprocess.run([sys.executable, "-m", "py_compile", "impl.py"], cwd=a, check=True)
        src_pyc = next(Path(a, "__pycache__").glob("*.pyc"))
        dst = Path(b, "__pycache__"); dst.mkdir()
        (dst / src_pyc.name).write_bytes(src_pyc.read_bytes())
        before = (dst / src_pyc.name).read_bytes()
        subprocess.run([sys.executable, "-c", "import impl"], cwd=b, check=True)
        after = (dst / src_pyc.name).read_bytes()
        return {"restored_pyc_rewritten_by_import": before != after,
                "meaning": "restored build output is stale (mtime header mismatch) and is recompiled"
                if before != after else "restored build output was used"}


def main(n_cheap=6, n_exp=4):
    install()
    tasks = build_tasks()
    # cost proxy: the previous interleaved run's independent wall time
    prev = json.loads(Path("../../results/interleaved.json").read_text())
    wall = {r["task"]: r["modes"]["independent"]["wall_s"] for r in prev["rows"]}
    ranked = sorted((t for t in tasks if t.id in wall), key=lambda t: wall[t.id])
    chosen = ranked[:n_cheap] + ranked[-n_exp:]
    root = Path(tempfile.mkdtemp(prefix="cheaprl-prof-"))
    rows = []
    engines = {m: runner.BenchEngine(root / m) for m in ("independent", "cache")}
    for i, spec in enumerate(chosen):
        order = ["independent", "cache"] if i % 2 == 0 else ["cache", "independent"]
        for m in order:
            TIMES.clear(); COUNTS.clear()
            r = engines[m].run_task(spec, m)
            rows.append({"task": spec.id, "mode": m, "tier": "cheap" if spec in ranked[:n_cheap] else "expensive",
                         "wall_s": r.wall_s, "ok": r.ok, "subprocesses": r.subprocesses,
                         "times_s": {k: round(v, 5) for k, v in TIMES.items()}, "counts": dict(COUNTS)})
            print(spec.id, m, round(r.wall_s, 3), {k: round(v, 3) for k, v in TIMES.items()}, flush=True)
    for e in engines.values():
        e.close()
    save("cache_profile.json", {"rows": rows, "pyc_probe": pyc_reuse_probe()})


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:]))
