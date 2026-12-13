"""Sound reuse of deterministic tool, test and build results.

One rule for every entry point (`run`, `test`, `build`), applied inside the cache so no
caller path can bypass it (F-20):

  * reuse only `cacheable(op_class, coverage, audited)` operations;
  * the key is recomputed at execution time from the dependency set plus what actually
    runs: argv, stdin, the FULL effective environment (F-21), the resolved executable's
    identity and, for Python, its version and prefix (F-03), and the current workspace
    tree or declared files (a stale `DependencySet` cannot produce a hit);
  * never store a transient outcome: timeout, signal/NTSTATUS crash, MemoryError (F-19);
  * never store a tree-covered result whose workspace changed while it ran: the operation
    had side effects, so it is not a pure function of its inputs;
  * every read is digest-verified; build outputs are restored only through
    `archive.safe_restore` (validated, staged, rolled back on failure: F-01, F-02);
  * all SQLite access goes through the store's lock (one connection, F-18).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional

from .archive import ArchiveRejected, pack, safe_restore
from .keys import Coverage, DependencySet, OpClass, cacheable, executable_identity, hash_files, hash_tree
from .store import ArtifactCorrupt, ArtifactMissing, ArtifactStore


class ReuseRefused(RuntimeError):
    """Raised when a caller asks to cache an operation that is not cacheable."""


@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    stores: int = 0
    refused: int = 0
    transient_not_stored: int = 0
    side_effects_not_stored: int = 0
    integrity_rejections: int = 0
    archives_rejected: int = 0
    avoided_seconds: float = 0.0
    lookup_seconds: float = 0.0

    def as_dict(self) -> dict:
        total = self.hits + self.misses
        d = dict(self.__dict__)
        d["hit_rate"] = (self.hits / total) if total else 0.0
        return d


TIMEOUT_RC = 124


def is_transient(rc: int, stderr: bytes) -> bool:
    """Outcomes that depend on load or resources rather than on the inputs."""
    return (rc == TIMEOUT_RC or rc < 0 or rc >= 0xC0000000  # timeout, POSIX signal, Windows NTSTATUS crash
            or b"MemoryError" in stderr[-4096:])


_SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    key        TEXT PRIMARY KEY,
    artifact   TEXT NOT NULL,
    kind       TEXT NOT NULL,
    duration_s REAL NOT NULL,
    created_at REAL NOT NULL
);
"""


def _exec(argv, cwd, env, timeout, input_bytes) -> tuple[int, bytes, bytes, float]:
    t0 = time.perf_counter()
    try:
        p = subprocess.run(argv, cwd=str(cwd), env=env, input=input_bytes, capture_output=True, timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = TIMEOUT_RC, e.stdout or b"", (e.stderr or b"") + b"\n[cheaprl timeout]"
    return rc, out, err, time.perf_counter() - t0


class ReuseCache:
    def __init__(self, store: ArtifactStore):
        self.store = store
        self._db = store._db
        self._lock = store._lock  # the store's connection is shared: one lock for every statement
        self.stats = CacheStats()
        with self._lock:
            self._db.executescript(_SCHEMA)

    # -- keys ------------------------------------------------------------
    def key_for(self, dep: DependencySet, argv: list[str], *, cwd, env: Optional[Mapping[str, str]],
                stdin: bytes = b"", coverage: Coverage, kind: str, extra=None) -> str:
        eff_env = dict(os.environ if env is None else env)
        live = {}
        if coverage is Coverage.FULL_TREE:
            live["tree"] = hash_tree(cwd, ignore=dep.tree_ignore)
        elif coverage is Coverage.DECLARED:
            live["files"] = hash_files({p: Path(cwd) / p for p in dep.files})
        parts = {"dep": dep.key(), "kind": kind, "argv": list(argv), "stdin": hashlib.sha256(stdin).hexdigest(),
                 "env": sorted(eff_env.items()), "exe": executable_identity(argv[0], eff_env, cwd),
                 "live": live, "extra": extra}
        return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    # -- storage ---------------------------------------------------------
    def _get_meta(self, key: str) -> Optional[tuple[dict, float]]:
        with self._lock:
            row = self._db.execute("SELECT artifact,duration_s FROM results WHERE key=?", (key,)).fetchone()
        if row is None:
            return None
        try:
            meta = json.loads(self.store.get(row[0], verify=True))
            if meta.get("key") != key:
                raise ValueError("key mismatch")
            return meta, row[1]
        except (ArtifactCorrupt, ArtifactMissing, ValueError, KeyError):
            self.stats.integrity_rejections += 1
            self._drop(key)
            return None

    def _drop(self, key: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM results WHERE key=?", (key,))

    def _put(self, key: str, kind: str, meta: dict, duration: float) -> None:
        meta = {"key": key, **meta}
        art = self.store.put(json.dumps(meta).encode())
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO results(key,artifact,kind,duration_s,created_at) VALUES(?,?,?,?,?)",
                             (key, art, kind, duration, time.time()))
        self.stats.stores += 1

    # -- tool / test results ---------------------------------------------
    def run(self, dep: DependencySet, argv: list[str], *, cwd: str | os.PathLike, env: Optional[dict] = None,
            timeout: float = 300.0, op_class: OpClass = OpClass.READ_ONLY, coverage: Coverage = Coverage.FULL_TREE,
            audited: bool = False, input_text: Optional[str] = None, max_output_bytes: int = 4 << 20) -> RunResult:
        stdin = input_text.encode() if input_text is not None else b""
        key = None
        t0 = time.perf_counter()
        if cacheable(op_class, coverage, audited=audited):
            key = self.key_for(dep, argv, cwd=cwd, env=env, stdin=stdin, coverage=coverage, kind="run")
            got = self._get_meta(key)
            if got is not None:
                meta, duration = got
                try:
                    out = self.store.get(meta["stdout"], verify=True)
                    err = self.store.get(meta["stderr"], verify=True)
                except (ArtifactCorrupt, ArtifactMissing):
                    self.stats.integrity_rejections += 1
                    self._drop(key)
                else:
                    self.stats.hits += 1
                    self.stats.avoided_seconds += duration
                    self.stats.lookup_seconds += time.perf_counter() - t0
                    return RunResult(meta["rc"], out.decode("utf-8", "replace"), err.decode("utf-8", "replace"),
                                     duration, cached=True)
        else:
            self.stats.refused += 1
        self.stats.lookup_seconds += time.perf_counter() - t0
        rc, out, err, duration = _exec(argv, cwd, env, timeout, stdin if input_text is not None else None)
        out, err = out[:max_output_bytes], err[:max_output_bytes]
        self.stats.misses += 1
        if key is not None:
            if is_transient(rc, err):
                self.stats.transient_not_stored += 1
            elif coverage is Coverage.FULL_TREE and self.key_for(
                    dep, argv, cwd=cwd, env=env, stdin=stdin, coverage=coverage, kind="run") != key:
                self.stats.side_effects_not_stored += 1
            else:
                self._put(key, "run", {"rc": rc, "stdout": self.store.put(out), "stderr": self.store.put(err)},
                          duration)
        return RunResult(rc, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), duration, cached=False)

    def test(self, dep: DependencySet, argv: list[str], **kw) -> RunResult:
        """A test is a read-only run: same key, same policy, same gates."""
        return self.run(dep, argv, **kw)

    # -- build outputs ---------------------------------------------------
    def build(self, dep: DependencySet, argv: list[str], *, cwd: str | os.PathLike, outputs: Iterable[str],
              env: Optional[dict] = None, timeout: float = 900.0, op_class: OpClass = OpClass.PURE,
              coverage: Coverage = Coverage.FULL_TREE, audited: bool = False) -> RunResult:
        """Run a build and cache its declared outputs. The key covers the inputs before the build."""
        outputs = sorted(outputs)
        key = None
        if cacheable(op_class, coverage, audited=audited):
            key = self.key_for(dep, argv, cwd=cwd, env=env, coverage=coverage, kind="build", extra=outputs)
            got = self._get_meta(key)
            if got is not None:
                meta, duration = got
                try:
                    safe_restore(self.store.get(meta["archive"], verify=True), cwd)
                except ArchiveRejected:
                    self.stats.archives_rejected += 1
                    self._drop(key)
                except (ArtifactCorrupt, ArtifactMissing, OSError):
                    self.stats.integrity_rejections += 1
                    self._drop(key)
                else:
                    self.stats.hits += 1
                    self.stats.avoided_seconds += duration
                    return RunResult(0, "", "", duration, cached=True)
        else:
            self.stats.refused += 1
        rc, out, err, duration = _exec(argv, cwd, env, timeout, None)
        self.stats.misses += 1
        if key is not None and rc == 0:
            self._put(key, "build", {"archive": self.store.put(pack(cwd, outputs))}, duration)
        elif key is not None and is_transient(rc, err):
            self.stats.transient_not_stored += 1
        return RunResult(rc, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), duration, cached=False)
