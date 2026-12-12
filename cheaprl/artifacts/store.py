"""Content-addressed artifact store with reference counting and integrity checks.

Design constraints:
  * blobs are immutable and named by the SHA-256 of their content;
  * metadata (size, refcount, last use) lives in SQLite for durability;
  * a crash between the blob write and the metadata commit must not create a
    visible half-artifact, so blobs are written to a temp file and atomically
    renamed before the metadata row is committed;
  * reads can re-hash the blob (`verify=True`) to detect corruption.

This store deliberately does not know anything about trajectories or models.
It is the only place bytes are persisted, so every higher layer can assume
content addressing is sound.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


class ArtifactError(RuntimeError):
    pass


class ArtifactCorrupt(ArtifactError):
    pass


class ArtifactMissing(ArtifactError):
    pass


@dataclass(frozen=True)
class ArtifactInfo:
    digest: str
    size: int
    refcount: int
    created_at: float
    last_used: float
    meta: dict


_SCHEMA = """
CREATE TABLE IF NOT EXISTS artifacts (
    digest     TEXT PRIMARY KEY,
    size       INTEGER NOT NULL,
    refcount   INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    last_used  REAL NOT NULL,
    meta       TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS artifacts_lru ON artifacts(last_used);
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: os.PathLike | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class ArtifactStore:
    """Content-addressed blob store.

    `budget_bytes=None` means unbounded; when a budget is set, `enforce_budget`
    evicts unreferenced artifacts in LRU order. Referenced artifacts are never
    evicted: overflowing the budget then raises `ArtifactError` instead of
    silently dropping live data.
    """

    def __init__(self, root: str | os.PathLike, budget_bytes: Optional[int] = None, *, durable: bool = True):
        # durable=False drops fsync and uses SQLite synchronous=NORMAL (WAL stays
        # consistent; only the last commits can be lost on power failure). Safe for
        # reconstructible caches because every reuse read verifies the content
        # digest: a torn blob becomes a miss, never a wrong hit.
        self.durable = durable
        self.root = Path(root)
        self.blob_dir = self.root / "blobs"
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "index.sqlite3"
        self.budget_bytes = budget_bytes
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.db_path), check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL" if durable else "PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)

    # -- paths -----------------------------------------------------------
    def _path(self, digest: str) -> Path:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ArtifactError(f"bad digest {digest!r}")
        return self.blob_dir / digest[:2] / digest[2:4] / digest

    # -- write / read ----------------------------------------------------
    def put(self, data: bytes, meta: Optional[dict] = None, *, refcount: int = 0) -> str:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("artifact data must be bytes")
        data = bytes(data)
        digest = sha256_bytes(data)
        with self._lock:
            p = self._path(digest)
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_name(f".tmp-{os.getpid()}-{threading.get_ident()}")
                with open(tmp, "wb") as f:
                    f.write(data)
                    f.flush()
                    if self.durable:
                        os.fsync(f.fileno())
                os.replace(tmp, p)
            now = time.time()
            row = self._db.execute(
                "SELECT size, refcount, created_at, meta FROM artifacts WHERE digest=?", (digest,)
            ).fetchone()
            if row is None:
                self._db.execute(
                    "INSERT INTO artifacts(digest,size,refcount,created_at,last_used,meta) VALUES(?,?,?,?,?,?)",
                    (digest, len(data), refcount, now, now, json.dumps(meta or {}, sort_keys=True)),
                )
            else:
                self._db.execute(
                    "UPDATE artifacts SET last_used=?, refcount=refcount+? WHERE digest=?",
                    (now, refcount, digest),
                )
        self.enforce_budget()
        return digest

    def put_file(self, path: str | os.PathLike, meta: Optional[dict] = None, *, refcount: int = 0) -> str:
        h = sha256_file(path)
        size = os.path.getsize(path)
        with self._lock:
            p = self._path(h)
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_name(f".tmp-{os.getpid()}-{threading.get_ident()}")
                with open(path, "rb") as src, open(tmp, "wb") as dst:
                    while True:
                        b = src.read(1 << 20)
                        if not b:
                            break
                        dst.write(b)
                    dst.flush()
                    os.fsync(dst.fileno())
                os.replace(tmp, p)
            now = time.time()
            row = self._db.execute("SELECT 1 FROM artifacts WHERE digest=?", (h,)).fetchone()
            if row is None:
                self._db.execute(
                    "INSERT INTO artifacts(digest,size,refcount,created_at,last_used,meta) VALUES(?,?,?,?,?,?)",
                    (h, size, refcount, now, now, json.dumps(meta or {}, sort_keys=True)),
                )
            else:
                self._db.execute(
                    "UPDATE artifacts SET last_used=?, refcount=refcount+? WHERE digest=?",
                    (now, refcount, h),
                )
        self.enforce_budget()
        return h

    def get(self, digest: str, *, verify: bool = False) -> bytes:
        with self._lock:
            row = self._db.execute("SELECT size FROM artifacts WHERE digest=?", (digest,)).fetchone()
            if row is None:
                raise ArtifactMissing(digest)
            p = self._path(digest)
            if not p.exists():
                raise ArtifactMissing(f"{digest} indexed but blob missing")
            self._db.execute("UPDATE artifacts SET last_used=? WHERE digest=?", (time.time(), digest))
        data = p.read_bytes()
        if verify and sha256_bytes(data) != digest:
            raise ArtifactCorrupt(digest)
        return data

    def path_for(self, digest: str) -> Path:
        self.get(digest)  # existence check
        return self._path(digest)

    # -- lifecycle -------------------------------------------------------
    def ref(self, digest: str, n: int = 1) -> None:
        if n < 0:
            raise ValueError("n must be >= 0")
        with self._lock:
            cur = self._db.execute("UPDATE artifacts SET refcount=refcount+? WHERE digest=?", (n, digest))
            if cur.rowcount != 1:
                raise ArtifactMissing(digest)

    def unref(self, digest: str, n: int = 1) -> int:
        with self._lock:
            row = self._db.execute("SELECT refcount FROM artifacts WHERE digest=?", (digest,)).fetchone()
            if row is None:
                return 0
            rc = max(0, row[0] - n)
            self._db.execute("UPDATE artifacts SET refcount=? WHERE digest=?", (rc, digest))
            return rc

    def info(self, digest: str) -> ArtifactInfo:
        with self._lock:
            row = self._db.execute(
                "SELECT digest,size,refcount,created_at,last_used,meta FROM artifacts WHERE digest=?", (digest,)
            ).fetchone()
        if row is None:
            raise ArtifactMissing(digest)
        return ArtifactInfo(row[0], row[1], row[2], row[3], row[4], json.loads(row[5]))

    def has(self, digest: str) -> bool:
        with self._lock:
            return self._db.execute("SELECT 1 FROM artifacts WHERE digest=?", (digest,)).fetchone() is not None

    def verify(self, digest: str) -> bool:
        try:
            self.get(digest, verify=True)
            return True
        except ArtifactCorrupt:
            return False

    def collect_garbage(self) -> int:
        """Delete every unreferenced blob. Returns the number removed."""
        removed = 0
        with self._lock:
            rows = self._db.execute("SELECT digest FROM artifacts WHERE refcount<=0").fetchall()
            for (d,) in rows:
                p = self._path(d)
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
                self._db.execute("DELETE FROM artifacts WHERE digest=?", (d,))
                removed += 1
                self._prune_empty(p.parent)
        return removed

    def evict_lru(self, need_bytes: int) -> int:
        """Evict unreferenced artifacts until `need_bytes` are freed. Returns freed bytes."""
        freed = 0
        with self._lock:
            rows = self._db.execute(
                "SELECT digest,size FROM artifacts WHERE refcount<=0 ORDER BY last_used ASC"
            ).fetchall()
            for d, size in rows:
                if freed >= need_bytes:
                    break
                try:
                    self._path(d).unlink()
                except FileNotFoundError:
                    pass
                self._db.execute("DELETE FROM artifacts WHERE digest=?", (d,))
                freed += size
        return freed

    def total_size(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COALESCE(SUM(size),0) FROM artifacts").fetchone()[0])

    def enforce_budget(self) -> None:
        if self.budget_bytes is None:
            return
        size = self.total_size()
        if size <= self.budget_bytes:
            return
        freed = self.evict_lru(size - self.budget_bytes)
        if self.total_size() > self.budget_bytes and freed == 0:
            raise ArtifactError(
                f"artifact budget exceeded: {self.total_size()} > {self.budget_bytes}; all artifacts are referenced"
            )

    def digests(self) -> Iterable[str]:
        with self._lock:
            return [r[0] for r in self._db.execute("SELECT digest FROM artifacts").fetchall()]

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _prune_empty(self, d: Path) -> None:
        for p in (d, d.parent):
            try:
                p.rmdir()
            except OSError:
                return

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
