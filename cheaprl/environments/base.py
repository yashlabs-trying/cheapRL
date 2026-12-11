"""Environment backends.

The engine needs cheap, isolated branching without a custom kernel. Three
backends are provided, in priority order:

  MemoryEnv    deterministic structured state, instant COW branching;
  FsEnv        isolated filesystem workspaces with snapshot/restore;
  ContainerEnv Docker, only where the host actually supports it.

Advanced backends (Firecracker, CRIU, os4agent/tfork) are *detected*, never
required. Their absence is reported, not hidden.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional


class EnvironmentError(RuntimeError):
    pass


class BackendUnavailable(EnvironmentError):
    pass


class FrozenEnvironment(EnvironmentError):
    pass


class IsolationError(EnvironmentError):
    pass


@dataclass(frozen=True)
class BackendStatus:
    name: str
    available: bool
    reason: str
    kernel_independent: bool


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=list).encode()


class MemoryEnv:
    """Deterministic key/value environment with copy-on-write branching.

    A child shares the parent's resolved mapping by reference until it writes.
    Once a node is forked it becomes frozen, which makes the shared ancestor
    genuinely immutable: branch A can never observe branch B's mutation.
    """

    def __init__(self, state: Optional[dict] = None, *, _parent: Optional["MemoryEnv"] = None):
        self._local: dict = dict(state or {})
        self._parent = _parent
        self._frozen = False
        self._version = 0

    # -- state -----------------------------------------------------------
    def get(self, key: str, default=None):
        if key in self._local:
            v = self._local[key]
            return default if v is _DELETED else v
        if self._parent is not None:
            return self._parent.get(key, default)
        return default

    def items(self) -> dict:
        base = self._parent.items() if self._parent is not None else {}
        base.update(self._local)
        return base

    def _write(self, key: str, value) -> None:
        if self._frozen:
            raise FrozenEnvironment("a forked ancestor is immutable; mutate a child instead")
        self._local[key] = value
        self._version += 1

    def set(self, key: str, value) -> None:
        self._write(key, value)

    def delete(self, key: str) -> None:
        if self._frozen:
            raise FrozenEnvironment("frozen")
        self._local[key] = _DELETED
        self._version += 1

    def apply(self, op: Mapping) -> None:
        for k, v in (op.get("set") or {}).items():
            self.set(k, v)
        for k in op.get("del") or []:
            self.delete(k)

    def state(self) -> dict:
        return {k: v for k, v in self.items().items() if v is not _DELETED}

    def digest(self) -> str:
        import hashlib
        return hashlib.sha256(_canonical(self.state())).hexdigest()

    # -- lifecycle -------------------------------------------------------
    def fork(self) -> "MemoryEnv":
        self._frozen = True
        return MemoryEnv(_parent=self)

    def snapshot(self) -> bytes:
        return _canonical(self.state())

    @classmethod
    def restore(cls, payload: bytes) -> "MemoryEnv":
        return cls(json.loads(payload))

    def release(self) -> None:
        self._local.clear()
        self._parent = None

    def memory_bytes(self) -> int:
        return len(self.snapshot())


class _Deleted:
    def __repr__(self):
        return "<deleted>"


_DELETED = _Deleted()


class FsEnv:
    """Isolated filesystem workspace.

    Branching copies (default) or hardlinks files; `run()` refuses to execute
    while hardlinked inodes are present unless explicitly allowed, because an
    external process could mutate a shared inode in place and corrupt the
    sibling branch.
    """

    SAFE_ENV = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE",
                "PYTHONPATH", "PYTHONHOME", "LANG", "LC_ALL")

    def __init__(self, root: str | os.PathLike, *, owned: bool = True):
        self.root = Path(root)
        self.owned = owned
        self._frozen = False
        if not self.root.exists():
            self.root.mkdir(parents=True)
        self._shared: set[str] = set()

    # -- io --------------------------------------------------------------
    def write(self, rel: str, data: bytes | str) -> Path:
        if self._frozen:
            raise FrozenEnvironment("a forked ancestor is immutable")
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, str):
            data = data.encode()
        if p.exists():
            p.unlink()  # never modify a shared inode in place
        p.write_bytes(data)
        self._shared.discard(rel)
        return p

    def read(self, rel: str) -> bytes:
        return (self.root / rel).read_bytes()

    def list(self) -> list[str]:
        return sorted(str(p.relative_to(self.root)).replace("\\", "/")
                      for p in self.root.rglob("*") if p.is_file())

    def digest(self) -> str:
        from ..artifacts.keys import DEFAULT_IGNORE, hash_tree
        return hash_tree(self.root, ignore=DEFAULT_IGNORE + (".cheaprl",))

    # -- branching -------------------------------------------------------
    def clone(self, dest: str | os.PathLike, *, strategy: str = "copy") -> "FsEnv":
        if strategy not in ("copy", "hardlink"):
            raise ValueError("strategy must be 'copy' or 'hardlink'")
        self._frozen = True
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        shared: set[str] = set()
        for p in sorted(self.root.rglob("*")):
            rel = p.relative_to(self.root)
            if p.is_dir():
                (dest / rel).mkdir(parents=True, exist_ok=True)
                continue
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            if strategy == "hardlink":
                try:
                    os.link(p, dest / rel)
                    shared.add(str(rel).replace("\\", "/"))
                    continue
                except OSError:
                    pass
            shutil.copy2(p, dest / rel)
        child = FsEnv(dest, owned=True)
        child._shared = shared
        return child

    def snapshot(self) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for rel in self.list():
                p = self.root / rel
                ti = tf.gettarinfo(str(p), arcname=rel)
                ti.mtime = ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                with open(p, "rb") as f:
                    tf.addfile(ti, f)
        return buf.getvalue()

    @classmethod
    def restore(cls, payload: bytes, dest: str | os.PathLike) -> "FsEnv":
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                target = (dest / m.name).resolve()
                if dest.resolve() not in target.parents:
                    raise EnvironmentError(f"unsafe archive path: {m.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                assert src is not None
                target.write_bytes(src.read())
        return cls(dest)

    # -- execution -------------------------------------------------------
    def check_aliasing(self) -> list[str]:
        """Files whose inode is shared with another branch (nlink > 1)."""
        out = []
        for rel in self._shared:
            p = self.root / rel
            try:
                if p.exists() and os.stat(p).st_nlink > 1:
                    out.append(rel)
            except OSError:
                pass
        return out

    def run(
        self,
        argv: list[str],
        *,
        timeout: float = 60.0,
        env: Optional[Mapping[str, str]] = None,
        allow_shared_inodes: bool = False,
        max_output_bytes: int = 1 << 20,
        stdin: Optional[str] = None,
    ) -> subprocess.CompletedProcess:
        aliased = self.check_aliasing()
        if aliased and not allow_shared_inodes:
            raise IsolationError(
                f"refusing to run: {len(aliased)} hardlinked file(s) could be mutated in place; "
                "call clone(strategy='copy') or allow_shared_inodes=True"
            )
        base_env = {k: os.environ[k] for k in self.SAFE_ENV if k in os.environ}
        if env:
            base_env.update(env)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                argv, cwd=str(self.root), env=base_env, input=stdin,
                capture_output=True, timeout=timeout,
            )
            return subprocess.CompletedProcess(argv, proc.returncode,
                                               (proc.stdout or b"")[:max_output_bytes],
                                               (proc.stderr or b"")[:max_output_bytes])
        except subprocess.TimeoutExpired as e:
            return subprocess.CompletedProcess(argv, 124, (e.stdout or b"")[:max_output_bytes],
                                               ((e.stderr or b"") + b"\n[cheaprl timeout]")[:max_output_bytes])

    def release(self) -> None:
        if self.owned:
            shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class ContainerEnv:
    """Docker backend. Only usable when a daemon is reachable."""

    def __init__(self, image: str):
        self.image = image
        self.container: Optional[str] = None

    @staticmethod
    def detect() -> BackendStatus:
        exe = shutil.which("docker")
        if exe is None:
            return BackendStatus("docker", False, "docker binary not found", True)
        try:
            r = subprocess.run([exe, "info"], capture_output=True, timeout=15)
            if r.returncode != 0:
                return BackendStatus("docker", False, "docker info failed (daemon unreachable)", True)
            return BackendStatus("docker", True, "docker daemon reachable", True)
        except (OSError, subprocess.TimeoutExpired) as e:
            return BackendStatus("docker", False, f"probe failed: {type(e).__name__}", True)

    def create(self) -> str:
        exe = shutil.which("docker")
        if exe is None:
            raise BackendUnavailable("docker is not installed")
        r = subprocess.run([exe, "run", "-d", "--rm", "--network=none", self.image,
                            "sleep", "infinity"], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise BackendUnavailable(r.stderr.strip()[-500:])
        self.container = r.stdout.strip()
        return self.container

    def run(self, argv: list[str], *, timeout: float = 60.0) -> subprocess.CompletedProcess:
        if self.container is None:
            raise EnvironmentError("container not created")
        return subprocess.run(["docker", "exec", self.container, *argv],
                              capture_output=True, timeout=timeout)

    def commit(self, tag: str) -> str:
        if self.container is None:
            raise EnvironmentError("container not created")
        r = subprocess.run(["docker", "commit", self.container, tag], capture_output=True, text=True)
        if r.returncode != 0:
            raise EnvironmentError(r.stderr.strip())
        return r.stdout.strip()

    def release(self) -> None:
        if self.container:
            subprocess.run(["docker", "rm", "-f", self.container], capture_output=True)
            self.container = None


def probe_advanced_backends() -> dict[str, BackendStatus]:
    exe = lambda n: shutil.which(n) is not None
    linux_root = os.name == "posix" and hasattr(os, "geteuid") and os.geteuid() == 0
    return {
        "firecracker": BackendStatus("firecracker", exe("firecracker"),
                                     "binary present" if exe("firecracker") else "binary not found", False),
        "criu": BackendStatus("criu", exe("criu"), "binary present" if exe("criu") else "binary not found", False),
        "os4agent": BackendStatus("os4agent", linux_root and os.path.exists("/usr/bin/podman-tfork"),
                                  "requires Linux root + patched kernel + btrfs + podman-tfork", False),
    }


def backend_report() -> dict:
    return {
        "memory": BackendStatus("memory", True, "pure Python, deterministic", True).__dict__,
        "filesystem": BackendStatus("filesystem", True, "isolated temp workspace", True).__dict__,
        "docker": ContainerEnv.detect().__dict__,
        **{k: v.__dict__ for k, v in probe_advanced_backends().items()},
    }
