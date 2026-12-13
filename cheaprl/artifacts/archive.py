"""Deterministic workspace archives and a validated, transactional restore.

`safe_restore` is the only place cheapRL extracts an archive (build-cache outputs and
workspace snapshots). It never trusts member names:

  * the whole archive is validated before any destination is touched: only regular
    files and directories; no absolute, drive-qualified, backslash or `..` paths; no
    symbolic links, hard links, devices or FIFOs; every resolved destination must stay
    inside the workspace (a symlink already present in the workspace that points
    outside is caught by `resolve()`);
  * contents are staged in a private directory inside the workspace, then moved into
    place; existing files are backed up first and put back if any move fails, so a
    failed restore leaves the workspace as it was (F-01, F-02).
"""

from __future__ import annotations

import io
import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Iterable


class ArchiveRejected(ValueError):
    """The archive contains a member that could escape or corrupt the workspace."""


def pack(root: str | os.PathLike, rels: Iterable[str]) -> bytes:
    """Tar the given workspace-relative files (directories are walked), metadata zeroed."""
    root = Path(root)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for rel in sorted(rels):
            p = root / rel
            if not p.exists():
                continue
            files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
            for q in files:
                ti = tf.gettarinfo(str(q), arcname=q.relative_to(root).as_posix())
                ti.mtime = ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                with open(q, "rb") as f:
                    tf.addfile(ti, f)
    return buf.getvalue()


def _validated(tf: tarfile.TarFile, root: Path) -> list[tuple[tarfile.TarInfo, Path]]:
    plan = []
    for m in tf.getmembers():
        name = m.name
        p = PurePosixPath(name)
        if (not name or p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name
                or "\x00" in name):
            raise ArchiveRejected(f"unsafe member path {name!r}")
        if m.isdir():
            continue
        if not m.isfile():  # symlink, hard link, device, FIFO
            raise ArchiveRejected(f"non-regular member {name!r} (type {m.type!r})")
        dest = (root / p).resolve()
        if dest == root or root not in dest.parents:
            raise ArchiveRejected(f"member {name!r} resolves outside the workspace")
        if dest.is_dir():
            raise ArchiveRejected(f"member {name!r} would replace a directory")
        plan.append((m, dest))
    return plan


def safe_restore(blob: bytes, dest: str | os.PathLike) -> list[str]:
    """Restore `blob` into `dest`. Returns the restored relative paths. Raises ArchiveRejected
    (workspace untouched) for an unsafe archive; any other failure is rolled back."""
    root = Path(dest).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r") as tf:
        plan = _validated(tf, root)
        stage = Path(tempfile.mkdtemp(prefix=".cheaprl-restore-", dir=root))
        try:
            staged = []
            for i, (m, target) in enumerate(plan):
                src = tf.extractfile(m)
                if src is None:
                    raise ArchiveRejected(f"unreadable member {m.name!r}")
                tmp = stage / f"n{i}"
                tmp.write_bytes(src.read())
                staged.append((tmp, target))
            done: list[tuple[Path, Path | None]] = []  # (target, backup or None if newly created)
            try:
                for i, (tmp, target) in enumerate(staged):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    backup = None
                    if target.exists():
                        backup = stage / f"b{i}"
                        os.replace(target, backup)
                    done.append((target, backup))
                    os.replace(tmp, target)
            except BaseException:
                for target, backup in reversed(done):
                    try:
                        if backup is not None:
                            os.replace(backup, target)
                        elif target.exists():
                            target.unlink()
                    except OSError:
                        pass
                raise
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    return [m.name for m, _ in plan]
