"""Workspace environments and the package error types.

FsEnv gives isolated *filesystem* workspaces (copy, snapshot, restore) for the benchmark engine. It is NOT a
security sandbox: programs it runs execute with the host user's rights. Untrusted generated code runs only in
cheaprl.environments.sandbox.Sandbox (bubblewrap + rlimits), which refuses to run when isolation is unavailable.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Mapping, Optional


class EnvironmentError(RuntimeError):
    pass


class FrozenEnvironment(EnvironmentError):
    pass


class IsolationError(EnvironmentError):
    pass


class FsEnv:
    """Private filesystem workspace for TRUSTED programs (fixed task scripts, tests you wrote).

    NOT a security sandbox: the child runs as the current user with no filesystem, network,
    process or resource isolation. Model-generated code must run in
    `cheaprl.environments.sandbox.Sandbox`, which refuses to run when isolation is unavailable.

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
        from ..artifacts.archive import pack
        return pack(self.root, self.list())

    @classmethod
    def restore(cls, payload: bytes, dest: str | os.PathLike) -> "FsEnv":
        from ..artifacts.archive import safe_restore
        safe_restore(payload, dest)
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
