"""Sound reuse of tool, build, test, and experiment results.

Every entry is keyed by a `DependencySet`. A lookup recomputes the dependency
set from the current filesystem/environment, so a changed input produces a
different key and therefore a miss. Mutating/external/nondeterministic
operations are executed but never stored.

Counters distinguish:
  * `hits`            -> a lookup found a valid entry;
  * `avoided_seconds` -> sum of the measured durations of the avoided runs.
The second number is an estimate of saved work, not a performance claim.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

from .keys import Coverage, DependencySet, OpClass, cacheable
from .store import ArtifactCorrupt, ArtifactMissing, ArtifactStore, sha256_bytes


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
    avoided_seconds: float = 0.0
    lookup_seconds: float = 0.0
    integrity_rejections: int = 0
    bookkeeping_seconds: float = 0.0

    def as_dict(self) -> dict:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "stores": self.stores,
            "refused": self.refused,
            "hit_rate": (self.hits / total) if total else 0.0,
            "avoided_seconds": round(self.avoided_seconds, 6),
            "lookup_seconds": round(self.lookup_seconds, 6),
            "integrity_rejections": self.integrity_rejections,
            "bookkeeping_seconds": round(self.bookkeeping_seconds, 6),
        }


_SCHEMA = """
CREATE TABLE IF NOT EXISTS tool_cache (
    key        TEXT PRIMARY KEY,
    artifact   TEXT NOT NULL,
    created_at REAL NOT NULL,
    last_used  REAL NOT NULL,
    hits       INTEGER NOT NULL DEFAULT 0,
    op         TEXT NOT NULL,
    coverage   TEXT NOT NULL,
    duration_s REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS build_cache (
    key        TEXT PRIMARY KEY,
    artifact   TEXT NOT NULL,
    created_at REAL NOT NULL,
    duration_s REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS test_cache (
    key        TEXT PRIMARY KEY,
    artifact   TEXT NOT NULL,
    created_at REAL NOT NULL,
    duration_s REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS experiment_cache (
    key        TEXT PRIMARY KEY,
    record     TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


class ReuseCache:
    def __init__(self, store: ArtifactStore, *, lock_timeout: float = 600.0):
        self.store = store
        self._lock = threading.RLock()
        self.timeout = lock_timeout
        self.stats = CacheStats()
        db = store._db  # shared connection/index; the store owns durability
        self._db = db
        self._db.executescript(_SCHEMA)

    # -- generic tool results -------------------------------------------
    def lookup(self, dep: DependencySet, op_class: OpClass, coverage: Coverage) -> Optional[RunResult]:
        t0 = time.perf_counter()
        try:
            if not cacheable(op_class, coverage):
                return None
            key = dep.key()
            row = self._db.execute(
                "SELECT artifact,duration_s FROM tool_cache WHERE key=?", (key,)
            ).fetchone()
            if row is None:
                return None
            artifact, duration = row
            if not self.store.has(artifact):
                return None
            try:
                meta = json.loads(self.store.get(artifact, verify=True))
                if meta.get("key") != key:
                    return None
                out = self.store.get(meta["stdout"], verify=True)
                err = self.store.get(meta["stderr"], verify=True)
            except (ArtifactCorrupt, ArtifactMissing, ValueError, KeyError):
                self.stats.integrity_rejections += 1
                return None
            self._db.execute(
                "UPDATE tool_cache SET hits=hits+1,last_used=? WHERE key=?", (time.time(), key)
            )
            self.stats.hits += 1
            self.stats.avoided_seconds += duration
            return RunResult(meta["rc"], out.decode("utf-8", "replace"), err.decode("utf-8", "replace"),
                             duration, cached=True)
        finally:
            self.stats.lookup_seconds += time.perf_counter() - t0

    def run(
        self,
        dep: DependencySet,
        argv: list[str],
        *,
        cwd: str | os.PathLike,
        env: Optional[dict] = None,
        timeout: float = 300.0,
        op_class: OpClass = OpClass.READ_ONLY,
        coverage: Coverage = Coverage.FULL_TREE,
        input_text: Optional[str] = None,
        max_output_bytes: int = 4 << 20,
    ) -> RunResult:
        hit = self.lookup(dep, op_class, coverage)
        if hit is not None:
            return hit
        if not cacheable(op_class, coverage):
            self.stats.refused += 1
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                argv, cwd=str(cwd), env=env, input=input_text,
                capture_output=True, timeout=timeout,
            )
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as e:
            rc = 124
            out = e.stdout or b""
            err = (e.stderr or b"") + b"\n[cheaprl timeout]"
        duration = time.perf_counter() - t0
        out, err = out[:max_output_bytes], err[:max_output_bytes]
        self.stats.misses += 1
        if cacheable(op_class, coverage):
            meta_blob = json.dumps({
                "key": dep.key(), "rc": rc,
                "stdout": self.store.put(out), "stderr": self.store.put(err),
            }).encode()
            art = self.store.put(meta_blob)
            with self._lock:
                self._db.execute(
                    "INSERT OR REPLACE INTO tool_cache(key,artifact,created_at,last_used,hits,op,coverage,duration_s)"
                    " VALUES(?,?,?,?,0,?,?,?)",
                    (dep.key(), art, time.time(), time.time(), dep.op, coverage.value, duration),
                )
            self.stats.stores += 1
        return RunResult(rc, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), duration, cached=False)

    # -- build outputs ---------------------------------------------------
    def build(
        self,
        dep: DependencySet,
        argv: list[str],
        *,
        cwd: str | os.PathLike,
        outputs: Iterable[str],
        env: Optional[dict] = None,
        timeout: float = 900.0,
    ) -> RunResult:
        """Run a build and cache its declared output paths as a tar blob."""
        cwd = Path(cwd)
        key = dep.key()
        row = self._db.execute("SELECT artifact,duration_s FROM build_cache WHERE key=?", (key,)).fetchone()
        if row is not None and self.store.has(row[0]):
            duration = row[1]
            try:
                blob = self.store.get(row[0], verify=True)
            except ArtifactCorrupt:
                self.stats.integrity_rejections += 1
                blob = None
            if blob is not None:
                try:
                    self._restore_tar(blob, cwd)
                except Exception:
                    self.stats.integrity_rejections += 1
                else:
                    self.stats.hits += 1
                    self.stats.avoided_seconds += duration
                    return RunResult(0, "", "", duration, cached=True)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(argv, cwd=str(cwd), env=env, capture_output=True, timeout=timeout)
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as e:
            rc, out, err = 124, e.stdout or b"", (e.stderr or b"") + b"\n[cheaprl timeout]"
        duration = time.perf_counter() - t0
        self.stats.misses += 1
        if rc == 0:
            blob = self._tar_outputs(cwd, outputs)
            art = self.store.put(blob)
            with self._lock:
                self._db.execute(
                    "INSERT OR REPLACE INTO build_cache(key,artifact,created_at,duration_s) VALUES(?,?,?,?)",
                    (key, art, time.time(), duration),
                )
            self.stats.stores += 1
        return RunResult(rc, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), duration, cached=False)

    @staticmethod
    def _tar_outputs(cwd: Path, outputs: Iterable[str]) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for rel in sorted(outputs):
                p = cwd / rel
                if not p.exists():
                    continue
                names = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
                for q in names:
                    ti = tf.gettarinfo(str(q), arcname=str(q.relative_to(cwd)).replace("\\", "/"))
                    ti.mtime = 0
                    ti.uid = ti.gid = 0
                    with open(q, "rb") as f:
                        tf.addfile(ti, f)
        return buf.getvalue()

    @staticmethod
    def _restore_tar(blob: bytes, cwd: Path) -> None:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r") as tf:
            for m in tf.getmembers():
                if m.isfile():
                    dest = cwd / m.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(m)
                    assert src is not None
                    dest.write_bytes(src.read())

    # -- test results ----------------------------------------------------
    def test(self, dep: DependencySet, argv: list[str], *, cwd: str | os.PathLike,
             env: Optional[dict] = None, timeout: float = 900.0,
             coverage: Coverage = Coverage.FULL_TREE) -> RunResult:
        tb = time.perf_counter()
        key = dep.key()
        row = self._db.execute("SELECT artifact,duration_s FROM test_cache WHERE key=?", (key,)).fetchone()
        if row is not None and self.store.has(row[0]):
            try:
                meta = json.loads(self.store.get(row[0], verify=True))
                if meta.get("key") == key:
                    out = self.store.get(meta["stdout"], verify=True)
                    err = self.store.get(meta["stderr"], verify=True)
                    self.stats.hits += 1
                    self.stats.avoided_seconds += row[1]
                    self.stats.bookkeeping_seconds += time.perf_counter() - tb
                    return RunResult(meta["rc"], out.decode("utf-8", "replace"),
                                     err.decode("utf-8", "replace"), row[1], cached=True)
            except (ArtifactCorrupt, ArtifactMissing, ValueError, KeyError):
                self.stats.integrity_rejections += 1
        lookup_s = time.perf_counter() - tb
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(argv, cwd=str(cwd), env=env, capture_output=True, timeout=timeout)
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as e:
            rc, out, err = 124, e.stdout or b"", (e.stderr or b"") + b"\n[cheaprl timeout]"
        duration = time.perf_counter() - t0
        self.stats.misses += 1
        tw = time.perf_counter()
        if coverage is Coverage.FULL_TREE or coverage is Coverage.DECLARED:
            meta = {"key": key, "rc": rc, "stdout": self.store.put(out), "stderr": self.store.put(err)}
            art = self.store.put(json.dumps(meta).encode())
            with self._lock:
                self._db.execute(
                    "INSERT OR REPLACE INTO test_cache(key,artifact,created_at,duration_s) VALUES(?,?,?,?)",
                    (key, art, time.time(), duration),
                )
            self.stats.stores += 1
        self.stats.bookkeeping_seconds += lookup_s + (time.perf_counter() - tw)
        return RunResult(rc, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), duration, cached=False)

    # -- experiment records ---------------------------------------------
    def record_experiment(self, fingerprint: dict, record: dict, *, source: str = "measured") -> bool:
        """Deduplicate an experiment measurement. Returns True if newly recorded."""
        if source not in ("measured", "simulated"):
            raise ValueError("source must be 'measured' or 'simulated'")
        key = sha256_bytes(json.dumps({"fingerprint": fingerprint, "source": source},
                                      sort_keys=True, separators=(",", ":")).encode())
        row = self._db.execute("SELECT 1 FROM experiment_cache WHERE key=?", (key,)).fetchone()
        if row is not None:
            self.stats.hits += 1
            return False
        payload = {"fingerprint": fingerprint, "record": record, "source": source, "at": time.time()}
        with self._lock:
            self._db.execute(
                "INSERT INTO experiment_cache(key,record,created_at) VALUES(?,?,?)",
                (key, json.dumps(payload), time.time()),
            )
        self.stats.stores += 1
        return True

    def get_experiment(self, fingerprint: dict, *, source: str = "measured") -> Optional[dict]:
        key = sha256_bytes(json.dumps({"fingerprint": fingerprint, "source": source},
                                      sort_keys=True, separators=(",", ":")).encode())
        row = self._db.execute("SELECT record FROM experiment_cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None
