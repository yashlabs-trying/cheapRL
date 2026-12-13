"""Isolated executor for untrusted (model-generated) code: bubblewrap on Linux, or bubblewrap inside WSL2 on Windows.

Guarantees (enforced by the kernel, not by Python): no network, no host filesystem beyond read-only /usr, no
credentials or repositories, private PID space, CPU/wall/memory/process/file-size/open-file limits and a size-capped
private /work that is discarded after every run. No state survives between runs.

`Sandbox.run` refuses (SandboxUnavailable) unless bubblewrap is reachable AND a canary job has confirmed, on this
host, that the network and the host filesystem are invisible from inside. Infrastructure failures raise
SandboxInfraError after bounded retries; callers must never score them as a wrong answer.
/work is a private tmpfs capped in bytes and in inodes (number of files).
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .base import EnvironmentError

_RUNNER = (Path(__file__).with_name("_bwrap_runner.py")).read_bytes()
_BOOT = "import sys,base64;exec(base64.b64decode(sys.argv[1]))"
_CANARY = r"""
import os, socket
assert not os.path.exists('/mnt/c') and not os.path.exists('/home') and not os.path.exists('/root/.ssh'), 'host fs visible'
assert not [k for k in os.environ if k not in ('PATH', 'HOME', 'PYTHONDONTWRITEBYTECODE', 'PWD', 'SHLVL', '_', 'LC_CTYPE')], 'env leaked'
try:
    socket.create_connection(('1.1.1.1', 53), timeout=2); raise SystemExit('network reachable')
except OSError:
    pass
print('canary-ok')
"""


class SandboxUnavailable(EnvironmentError):
    """Enforceable isolation is not available here: untrusted code must not run."""


class SandboxInfraError(EnvironmentError):
    """The sandbox machinery failed (not the program). Retry or abort; never score as a wrong answer."""


@dataclass(frozen=True)
class SandboxLimits:
    timeout_s: int = 10
    mem_mb: int = 512
    nproc: int = 64
    fsize_mb: int = 16
    nofile: int = 64
    work_mb: int = 64
    inodes: int = 4096
    out_limit: int = 8000  # bytes of stdout returned (tail)


class Sandbox:
    def __init__(self, limits: SandboxLimits = SandboxLimits(), *, wsl_distro: str = "Ubuntu", retries: int = 4):
        self.limits, self.distro, self.retries = limits, wsl_distro, retries
        if sys.platform.startswith("linux"):
            self.mode = "linux" if shutil.which("bwrap") and shutil.which("prlimit") else None
        elif os.name == "nt":
            self.mode = "wsl" if shutil.which("wsl") else None
        else:
            self.mode = None
        self._verified = False
        self.infra_retries = 0

    def _host_argv(self) -> list[str]:
        boot = [_BOOT, base64.b64encode(_RUNNER).decode()]
        if self.mode == "linux":
            return ["python3", "-I", "-c", *boot]
        return ["wsl", "-d", self.distro, "--", "/usr/bin/python3", "-I", "-c", *boot]

    def _batch(self, jobs: list[dict]) -> list[dict]:
        payload = json.dumps(jobs).encode()
        wall = max(j["limits"]["timeout_s"] + 6 for j in jobs) * len(jobs) + 60
        err = ""
        for attempt in range(self.retries):
            try:
                r = subprocess.run(self._host_argv(), input=payload, capture_output=True, timeout=wall)
                lines = r.stdout.decode("utf-8", "replace").strip().splitlines()
                if r.returncode == 0 and lines and lines[-1].startswith("["):
                    out = json.loads(lines[-1])
                    bad = [o["infra_error"] for o in out if "infra_error" in o]
                    if len(out) == len(jobs) and not bad:
                        return out
                    err = f"runner reported {bad[:1] or 'wrong result count'}"
                else:
                    err = f"host rc={r.returncode} stderr={r.stderr[-400:]!r}"
            except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError) as e:
                err = repr(e)[:400]
            self.infra_retries += 1
            time.sleep(1.5 * (attempt + 1))
        raise SandboxInfraError(err)

    def _job(self, files: dict[str, str], argv: list[str], timeout_s: int | None, stdin: str = "") -> dict:
        lim = self.limits if timeout_s is None else SandboxLimits(**{**asdict(self.limits), "timeout_s": timeout_s})
        return {"files": files, "argv": argv, "limits": asdict(lim), "stdin": stdin}

    def verify(self) -> None:
        if self._verified:
            return
        if self.mode is None:
            raise SandboxUnavailable("bubblewrap is not reachable (need Linux bwrap+prlimit, or WSL2 with them)")
        r = self._batch([self._job({"canary.py": _CANARY}, ["python3", "-I", "canary.py"], None)])[0]
        if r["rc"] != 0 or "canary-ok" not in r["stdout"]:
            raise SandboxUnavailable(f"isolation canary failed: rc={r['rc']} {r['stderr'][-300:]}")
        self._verified = True

    def run(self, files: dict[str, str], argv: list[str], *, timeout_s: int | None = None) -> dict:
        """Run argv in a fresh sandbox seeded with `files`. Returns {rc, stdout, stderr, seconds}."""
        return self.run_many([(files, argv)], timeout_s=timeout_s)[0]

    def run_many(self, jobs: list[tuple], *, timeout_s: int | None = None) -> list[dict]:
        """Independent jobs in ONE host round trip; each still gets its own fresh sandbox. A job is (files, argv) or
        (files, argv, stdin): stdin never touches the sandbox filesystem (e.g. a verifier the program must not read)."""
        self.verify()
        return self._batch([self._job(j[0], j[1], timeout_s, *j[2:]) for j in jobs]) if jobs else []
