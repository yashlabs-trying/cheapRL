"""Dependency fingerprints and sound cache keys.

A cache key is only sound if it covers every input the operation reads. There is
no way to prove that for an arbitrary shell command, so this module makes
coverage explicit:

  Coverage.FULL_TREE  hash every entry under the working directory (conservative,
                      sound for self-contained operations such as builds/tests);
  Coverage.DECLARED   hash only the declared files, and only when the operation
                      was audited (`audited=True`);
  Coverage.NONE       never reusable.

`cacheable()` encodes the rule: uncertain coverage is a miss, mutation and
external/nondeterministic operations are never reused.

Tree coverage (Phase 5, F-21): only derived caches (`__pycache__`, `.pytest_cache`) and
cheapRL's own store are skipped. Dependency directories (`.venv`, `venv`, `node_modules`,
`site-packages`, `.git`) are no longer ignored: they are fingerprinted by metadata
(path, size, mtime_ns, mode) instead of content, so installs, upgrades and edits
invalidate the key without re-reading every installed file. An edit that preserves both
size and mtime_ns inside such a directory is the remaining, documented blind spot.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, Mapping, Optional


class OpClass(str, Enum):
    PURE = "pure"
    READ_ONLY = "read_only"
    MUTATING = "mutating"
    EXTERNAL = "external"
    NONDETERMINISTIC = "nondeterministic"


class Coverage(str, Enum):
    FULL_TREE = "full_tree"
    DECLARED = "declared"
    NONE = "none"


DEFAULT_IGNORE = ("__pycache__", ".pytest_cache", ".cheaprl")
STAT_ONLY_DIRS = (".git", ".venv", "venv", "node_modules", "site-packages")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree(root: str | os.PathLike, ignore: Iterable[str] = DEFAULT_IGNORE,
              stat_only: Iterable[str] = STAT_ONLY_DIRS) -> str:
    """Hash of the complete visible file tree, independent of traversal order.

    Includes relative path, entry kind, exec bit, size, and content (metadata only below a
    `stat_only` directory). Symlinks are hashed by their target rather than followed, so they
    cannot smuggle in unhashed content.
    """
    root = Path(root)
    ign, so = set(ignore), set(stat_only)
    entries: list[tuple] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ign)
        rel_dir = Path(dirpath).relative_to(root)
        meta_only = bool(so.intersection(rel_dir.parts))
        for d in dirnames:
            p = Path(dirpath) / d
            if p.is_symlink():
                entries.append((str(rel_dir / d).replace("\\", "/"), "link", 0, 0, os.readlink(p)))
        for f in sorted(filenames):
            p = Path(dirpath) / f
            rel = str(rel_dir / f).replace("\\", "/")
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                entries.append((rel, "link", 0, 0, os.readlink(p)))
            elif meta_only:
                entries.append((rel, "stat", st.st_size, st.st_mode, str(st.st_mtime_ns)))
            elif stat.S_ISREG(st.st_mode):
                entries.append((rel, "file", st.st_size, 1 if st.st_mode & stat.S_IXUSR else 0, hash_file(p)))
            else:
                entries.append((rel, "other", st.st_size, 0, ""))
    entries.sort()
    return _sha(json.dumps(entries, separators=(",", ":")).encode())


def hash_files(paths: Mapping[str, str | os.PathLike] | Iterable[str | os.PathLike]) -> dict[str, str]:
    """Hash a declared set of files. Missing files hash to 'MISSING'."""
    if isinstance(paths, Mapping):
        items = list(paths.items())
    else:
        items = [(str(p), p) for p in paths]
    out: dict[str, str] = {}
    for name, p in items:
        try:
            out[str(name)] = hash_file(p)
        except FileNotFoundError:
            out[str(name)] = "MISSING"
    return out


def env_fingerprint(names: Iterable[str], env: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    src = os.environ if env is None else env
    return {n: src.get(n, "UNSET") for n in sorted(names)}


def tool_version(argv: list[str]) -> str:
    """Best-effort tool identity. A failed probe is a distinct, honest value."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=20)
        text = (r.stdout or r.stderr).strip().splitlines()
        return text[0][:200] if text else f"rc={r.returncode}"
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"unavailable:{type(e).__name__}"


_EXE_MEMO: dict[tuple, str] = {}


def executable_identity(argv0: str, env: Optional[Mapping[str, str]] = None,
                        cwd: Optional[str | os.PathLike] = None) -> dict:
    """Identity of the program that will actually run: resolved path, size and mtime_ns; for a
    Python interpreter also its version, prefix and platform (probed once per identity), so an
    in-place upgrade or a different interpreter behind the same name changes the key (F-03)."""
    path = (os.environ if env is None else env).get("PATH")
    cand = argv0
    if cwd is not None and not os.path.isabs(cand) and (os.sep in cand or "/" in cand):
        cand = os.path.join(str(cwd), cand)
    found = cand if os.path.isfile(cand) else shutil.which(cand, path=path)
    if not found:
        return {"exe": argv0, "resolved": None}
    real = os.path.realpath(found)
    st = os.stat(real)
    out = {"exe": real, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    if Path(real).name.lower().startswith(("python", "pypy")):
        ident = (real, st.st_size, st.st_mtime_ns)
        if ident not in _EXE_MEMO:
            _EXE_MEMO[ident] = tool_version([real, "-I", "-c", "import sys,platform;"
                                             "print(sys.version.replace(chr(10),' '),sys.prefix,platform.machine())"])
        out["version"] = _EXE_MEMO[ident]
    return out


@dataclass(frozen=True)
class DependencySet:
    op: str
    op_version: str = "1"
    argv: tuple[str, ...] = ()
    cwd: str = ""
    stdin: str = ""
    env: Mapping[str, str] = field(default_factory=dict)
    files: Mapping[str, str] = field(default_factory=dict)
    tree_hash: Optional[str] = None
    tool_versions: Mapping[str, str] = field(default_factory=dict)
    policy: Mapping[str, str] = field(default_factory=dict)
    seed: Optional[int] = None
    tree_ignore: tuple[str, ...] = field(default=DEFAULT_IGNORE, compare=False)  # how tree_hash was computed

    def canonical(self) -> dict:
        return {
            "op": self.op,
            "op_version": self.op_version,
            "argv": list(self.argv),
            "cwd": self.cwd,
            "stdin": self.stdin,
            "env": dict(sorted(self.env.items())),
            "files": dict(sorted(self.files.items())),
            "tree": self.tree_hash,
            "tools": dict(sorted(self.tool_versions.items())),
            "policy": dict(sorted(self.policy.items())),
            "seed": self.seed,
        }

    def key(self) -> str:
        return _sha(json.dumps(self.canonical(), sort_keys=True, separators=(",", ":")).encode())


def cacheable(op_class: OpClass, coverage: Coverage, *, audited: bool = False) -> bool:
    if op_class not in (OpClass.PURE, OpClass.READ_ONLY):
        return False
    if coverage is Coverage.FULL_TREE:
        return True
    if coverage is Coverage.DECLARED and audited:
        return True
    return False


def build_dependency_set(
    *,
    op: str,
    op_class: OpClass,
    coverage: Coverage,
    cwd: str | os.PathLike,
    argv: Iterable[str] = (),
    declared_files: Optional[Iterable[str]] = None,
    env_names: Iterable[str] = (),
    env: Optional[Mapping[str, str]] = None,
    tool_probes: Optional[Mapping[str, list[str]]] = None,
    policy: Optional[Mapping[str, str]] = None,
    seed: Optional[int] = None,
    op_version: str = "1",
    normalize_cwd: bool = False,
    audited_path_independence: bool = False,
    ignore: Iterable[str] = DEFAULT_IGNORE,
) -> DependencySet:
    real_cwd = str(Path(cwd).resolve())
    cwd_s = real_cwd
    policy = dict(policy or {})
    if normalize_cwd:
        if not audited_path_independence:
            raise ValueError(
                "normalize_cwd is only sound for audited operations that do not read "
                "their absolute workspace path; pass audited_path_independence=True"
            )
        cwd_s = "<workspace>"
        policy["normalized_cwd"] = "audited-path-independent"
    files: dict[str, str] = {}
    tree = None
    if coverage is Coverage.FULL_TREE:
        tree = hash_tree(real_cwd, ignore=ignore)
    elif coverage is Coverage.DECLARED:
        if declared_files is None:
            raise ValueError("DECLARED coverage requires declared_files")
        files = hash_files({str(p): (Path(real_cwd) / p) for p in declared_files})
    tools = {name: tool_version(probe) for name, probe in (tool_probes or {}).items()}
    return DependencySet(
        op=op,
        op_version=op_version,
        argv=tuple(argv),
        cwd=cwd_s,
        env=env_fingerprint(env_names, env),
        files=files,
        tree_hash=tree,
        tool_versions=tools,
        policy=policy,
        seed=seed,
        tree_ignore=tuple(ignore),
    )
