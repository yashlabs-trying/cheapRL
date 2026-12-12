"""Benchmark driver for the 100-task engineering suite.

A task branch is materialized as an isolated workspace containing `impl.py` and
`check.py`. `check.py` runs correctness assertions and then times the benchmark
call in-process; the driver runs it in a subprocess so state cannot leak
between branches.

Comparison modes:
  independent : fresh workspace + fresh subprocess for every branch, no reuse
  cache       : workspace snapshots + content-addressed build/test reuse
  full        : cache + trajectory tree + artifact store accounting

The benchmark measures *engine overhead and reuse* on real programs. It does
not claim that an LLM agent solved the tasks; the implementations are recorded
action outcomes.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..artifacts import (
    ArtifactStore,
    Coverage,
    OpClass,
    ReuseCache,
    build_dependency_set,
    hash_tree,
)
from ..environments import FsEnv
from ..trajectory import ModelIdentity, TrajectoryTree
from .tasks import TaskSpec, build_tasks

CHECK_HEADER = r'''
import json, time, sys, traceback
from impl import *
{setup}

def __run_checks():
{checks_indented}

def __run_bench():
    return {bench}

try:
    __run_checks()
except Exception:
    print(json.dumps({{"ok": False, "phase": "checks", "error": traceback.format_exc()[-800:]}}))
    sys.exit(0)

if {bench_is_none}:
    print(json.dumps({{"ok": True, "seconds": None, "phase": "checks_only"}}))
    sys.exit(0)

try:
    __run_bench()
    best = None
    for _ in range({repeats}):
        t0 = time.perf_counter()
        __run_bench()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    print(json.dumps({{"ok": True, "seconds": best}}))
except Exception:
    print(json.dumps({{"ok": False, "phase": "bench", "error": traceback.format_exc()[-800:]}}))
'''


def check_script(spec: TaskSpec) -> str:
    checks = "\n".join("    " + line for line in spec.checks.splitlines())
    bench_is_none = "True" if spec.bench.strip() == "None" else "False"
    return CHECK_HEADER.format(checks_indented=checks, bench=spec.bench,
                               bench_is_none=bench_is_none, repeats=spec.repeats,
                               setup=spec.setup)


def materialize(spec: TaskSpec, src: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "impl.py").write_text(src)
    (dest / "check.py").write_text(check_script(spec))


def run_check(workspace: Path, timeout: float = 300.0) -> dict:
    t0 = time.perf_counter()
    try:
        r = subprocess.run([sys.executable, "check.py"], cwd=str(workspace),
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout", "wall_s": time.perf_counter() - t0}
    wall = time.perf_counter() - t0
    out = (r.stdout or "").strip().splitlines()
    payload = None
    for line in reversed(out):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                payload = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if payload is None:
        payload = {"ok": False, "error": (r.stderr or r.stdout or "no output")[-800:]}
    payload["wall_s"] = wall
    payload["returncode"] = r.returncode
    return payload


@dataclass
class BranchPlan:
    name: str
    source: str
    expect_ok: bool


def branch_plan(spec: TaskSpec) -> list[BranchPlan]:
    cosmetic = spec.fast + "\n# a materially identical candidate with a comment\n"
    broken = "def f(:\n    pass\n"
    return [
        BranchPlan("baseline", spec.slow, spec.baseline_ok),
        BranchPlan("candidate", spec.fast, True),
        BranchPlan("duplicate-1", spec.fast, True),
        BranchPlan("duplicate-2", spec.fast, True),
        BranchPlan("duplicate-3", spec.fast, True),
        BranchPlan("duplicate-4", spec.fast, True),
        BranchPlan("cosmetic", cosmetic, True),
        BranchPlan("broken", broken, False),
    ]


@dataclass
class TaskResult:
    task: str
    category: str
    param: int
    mode: str
    branches: list[dict] = field(default_factory=list)
    wall_s: float = 0.0
    subprocesses: int = 0
    cache_stats: dict = field(default_factory=dict)
    branch_create_ms: list[float] = field(default_factory=list)
    snapshot_bytes: int = 0
    ok: bool = True

    def as_dict(self) -> dict:
        return {
            "task": self.task, "category": self.category, "param": self.param,
            "mode": self.mode, "branches": self.branches, "wall_s": self.wall_s,
            "subprocesses": self.subprocesses, "cache_stats": self.cache_stats,
            "branch_create_ms": self.branch_create_ms, "snapshot_bytes": self.snapshot_bytes,
            "ok": self.ok,
        }


class BenchEngine:
    """`repaired=True` applies the measured cache repairs (CACHE_PROFITABILITY.md):
    non-durable cache store (digest-verified reads), one execution per miss, and no
    separate build subprocess for interpreted Python (the check compiles anyway)."""

    def __init__(self, root: str | os.PathLike, *, repaired: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.repaired = repaired
        self.store = ArtifactStore(self.root / "artifacts", budget_bytes=2 << 30, durable=not repaired)
        self.cache = ReuseCache(self.store)
        self.tree = TrajectoryTree(self.store, model=ModelIdentity("benchmark"), nonce="bench")
        self._workspace_seq = 0
        self.run_nonce = uuid.uuid4().hex[:8]
        (self.root / "ws").mkdir(parents=True, exist_ok=True)

    def _new_workspace(self, tag: str) -> FsEnv:
        self._workspace_seq += 1
        return FsEnv(self.root / "ws" / f"{self.run_nonce}-{self._workspace_seq:05d}-{tag}")

    def _run_cached(self, ws: FsEnv, *, op: str) -> dict:
        dep = build_dependency_set(op=op, op_class=OpClass.READ_ONLY, coverage=Coverage.FULL_TREE,
                                   cwd=ws.root, argv=[sys.executable, "check.py"],
                                   env_names=["PYTHONHASHSEED"], normalize_cwd=True,
                                   audited_path_independence=True)
        t0 = time.perf_counter()
        r = self.cache.test(dep, [sys.executable, "check.py"], cwd=ws.root)
        if r.cached or self.repaired:
            # stdout holds the JSON payload. The frozen engine ignored it on a miss
            # and executed check.py a second time (double execution per miss).
            for line in reversed(r.stdout.strip().splitlines()):
                if line.startswith("{"):
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    payload["cached"] = r.cached
                    payload["wall_s"] = 0.0 if r.cached else time.perf_counter() - t0
                    return payload
            if self.repaired and not r.cached:
                return {"ok": False, "error": (r.stderr or r.stdout or "no output")[-800:],
                        "cached": False, "wall_s": time.perf_counter() - t0}
        return run_check(ws.root)

    def run_task(self, spec: TaskSpec, mode: str) -> TaskResult:
        if mode not in ("independent", "cache", "full", "env", "tests"):
            raise ValueError(mode)
        use_env = mode in ("cache", "full", "env")
        use_cache = mode in ("cache", "full", "tests")
        res = TaskResult(task=spec.id, category=spec.category, param=spec.param, mode=mode)
        t0 = time.perf_counter()
        root_ws = self._new_workspace(f"{spec.id}-root")
        materialize(spec, spec.slow, root_ws.root)
        root_digest = root_ws.digest()
        snap_t0 = time.perf_counter()
        snap = root_ws.snapshot() if use_env else b""
        res.snapshot_bytes = len(snap)
        node = None
        if use_env:
            snap_art = self.store.put(snap, meta={"kind": "workspace_snapshot", "task": spec.id})
            if mode == "full":
                node = self.tree.create_root(spec.id, tokens=[], fs_state={"tree": root_digest},
                                             artifacts={"snapshot": snap_art})
            root_ws = FsEnv.restore(self.store.get(snap_art), self.root / "ws" / f"{self.run_nonce}-{spec.id}-restored")

        plan = branch_plan(spec)
        stats_before = dict(self.cache.stats.as_dict())
        for i, bp in enumerate(plan):
            bt = time.perf_counter()
            if use_env:
                ws = root_ws.clone(self.root / "ws" / f"{self.run_nonce}-{spec.id}-b{i}", strategy="copy")
            else:
                ws = FsEnv(tempfile.mkdtemp(prefix=f"cheaprl-{spec.id[:12]}-"))
                materialize(spec, spec.slow, ws.root)
            create_ms = (time.perf_counter() - bt) * 1000
            res.branch_create_ms.append(round(create_ms, 3))
            bt = time.perf_counter()
            # Every rollout first verifies the shared starting state. This is
            # the repeated, cacheable work a fork-heavy agent actually does.
            if use_cache:
                root_payload = self._run_cached(ws, op=f"root:{spec.id}")
                if not root_payload.get("cached"):
                    res.subprocesses += 1
            else:
                root_payload = run_check(ws.root)
                res.subprocesses += 1
            if bool(root_payload.get("ok")) != spec.baseline_ok:
                res.ok = False
                res.branches.append({"name": "root-verify", "ok": bool(root_payload.get("ok")),
                                     "expected_ok": spec.baseline_ok, "cached": False,
                                     "error": (root_payload.get("error") or "")[:300]})
            ws.write("impl.py", bp.source)
            ws.write("check.py", check_script(spec))
            branch_digest = ws.digest()
            if not use_cache:
                payload = run_check(ws.root)
                res.subprocesses += 1
            else:
                if not self.repaired:
                    # build cache: compile the candidate only (real work, declared output)
                    depb = build_dependency_set(op="py_compile", op_class=OpClass.PURE,
                                                coverage=Coverage.FULL_TREE, cwd=ws.root,
                                                argv=[sys.executable, "-m", "py_compile", "impl.py"],
                                                normalize_cwd=True, audited_path_independence=True)
                    built = self.cache.build(depb, [sys.executable, "-m", "py_compile", "impl.py"],
                                             cwd=ws.root, outputs=["__pycache__"])
                    if not built.cached:
                        res.subprocesses += 1
                payload = self._run_cached(ws, op=f"check:{spec.id}")
                if not payload.get("cached"):
                    res.subprocesses += 1
                if mode == "full" and node is not None:
                    self.tree.append_transition(
                        node.id, tokens=[i], tool={"branch": bp.name},
                        fs_state={"tree": branch_digest},
                        artifacts={f"result-{i}": json.dumps(payload).encode()},
                        reward=1.0 if payload.get("ok") else 0.0,
                    )
            wall = time.perf_counter() - bt
            got_ok = bool(payload.get("ok"))
            res.branches.append({
                "name": bp.name, "ok": got_ok, "expected_ok": bp.expect_ok,
                "seconds": payload.get("seconds"), "cached": payload.get("cached", False),
                "wall_s": round(wall, 4), "error": (payload.get("error") or "")[:300],
            })
            if got_ok != bp.expect_ok:
                res.ok = False
            if not use_env:
                ws.release()

        res.wall_s = time.perf_counter() - t0
        after = self.cache.stats.as_dict()
        res.cache_stats = {
            k: (after[k] - stats_before.get(k, 0)) if isinstance(after[k], (int, float)) else after[k]
            for k in after
        }
        if res.cache_stats.get("misses") is not None:
            h, m = res.cache_stats["hits"], res.cache_stats["misses"]
            res.cache_stats["hit_rate"] = h / (h + m) if (h + m) else 0.0
        root_ws.release()
        return res

    def close(self):
        self.store.close()


def run_suite(tasks: Optional[list[TaskSpec]] = None, modes: tuple[str, ...] = ("independent", "cache", "full"),
              limit: Optional[int] = None, results_dir: str | os.PathLike = "results",
              root_dir: Optional[str | os.PathLike] = None, tag: str = "engine_benchmark") -> dict:
    tasks = tasks or build_tasks()
    if limit:
        tasks = tasks[:limit]
    root = Path(root_dir) if root_dir else Path(tempfile.mkdtemp(prefix="cheaprl-bench-"))
    root.mkdir(parents=True, exist_ok=True)
    out = {"tasks": len(tasks), "modes": list(modes), "results": {}, "started": time.time()}
    try:
        for mode in modes:
            engine = BenchEngine(root / mode)
            rows = []
            try:
                for i, spec in enumerate(tasks):
                    r = engine.run_task(spec, mode)
                    rows.append(r.as_dict())
                    if (i + 1) % 10 == 0:
                        print(f"[{mode}] {i + 1}/{len(tasks)}", flush=True)
            finally:
                engine.close()
            out["results"][mode] = rows
    finally:
        if root_dir is None:
            shutil.rmtree(root, ignore_errors=True)
    out["finished"] = time.time()
    out["elapsed_s"] = out["finished"] - out["started"]
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    path = Path(results_dir) / f"{tag}.json"
    path.write_text(json.dumps(out, indent=1))
    out["path"] = str(path)
    return out


def summarize(out: dict) -> dict:
    summary = {}
    for mode, rows in out["results"].items():
        passes = sum(1 for r in rows if r["ok"])
        sub = sum(r["subprocesses"] for r in rows)
        wall = sum(r["wall_s"] for r in rows)
        hits = sum((r["cache_stats"] or {}).get("hits", 0) for r in rows)
        misses = sum((r["cache_stats"] or {}).get("misses", 0) for r in rows)
        avoided = sum((r["cache_stats"] or {}).get("avoided_seconds", 0.0) for r in rows)
        creates = [v for r in rows for v in r["branch_create_ms"]]
        summary[mode] = {
            "tasks": len(rows), "correct": passes,
            "subprocesses": sub, "wall_s": round(wall, 3),
            "cache_hit_rate": hits / (hits + misses) if (hits + misses) else None,
            "cache_hits": hits, "cache_misses": misses,
            "avoided_seconds": round(avoided, 3),
            "branch_create_ms_mean": round(sum(creates) / len(creates), 3) if creates else None,
            "branch_create_ms_p95": sorted(creates)[int(0.95 * (len(creates) - 1))] if creates else None,
        }
    return summary
