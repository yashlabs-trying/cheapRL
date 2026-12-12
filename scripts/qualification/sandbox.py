"""Windows-side client: run files+argv inside the WSL bubblewrap sandbox (see sandbox_runner.py)."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

RUNNER_SRC = Path(__file__).with_name("sandbox_runner.py")
RUNNER_WSL = "/tmp/cheaprl_sandbox_runner.py"
_installed = False


def _install():
    global _installed
    if not _installed:
        subprocess.run(["wsl", "-d", "Ubuntu", "--", "bash", "-c", f"cat > {RUNNER_WSL}"],
                       input=RUNNER_SRC.read_bytes(), check=True, capture_output=True)
        _installed = True


class SandboxInfraError(RuntimeError):
    """The sandbox itself failed (WSL/bwrap/runner), as opposed to the tested program failing.
    Never score this as a wrong answer: retry, then raise."""


INFRA_LOG = Path(__file__).resolve().parents[2] / "results" / "qualification" / "sandbox_infra_errors.jsonl"


def run(files: dict[str, str], argv: list[str], *, timeout: int = 10, mem_mb: int = 512, retries: int = 4) -> dict:
    global _installed
    job = json.dumps({"files": files, "argv": argv, "timeout": timeout, "mem_mb": mem_mb})
    err = ""
    for attempt in range(retries):
        try:
            _install()
            r = subprocess.run(["wsl", "-d", "Ubuntu", "--", "/usr/bin/python3", RUNNER_WSL], input=job.encode(),
                               capture_output=True, timeout=timeout + 60)
            lines = r.stdout.decode("utf-8", "replace").strip().splitlines()
            if r.returncode == 0 and lines and lines[-1].startswith("{"):
                out = json.loads(lines[-1])
                out["infra_attempts"] = attempt + 1
                return out
            err = f"rc={r.returncode} stdout={r.stdout[-300:]!r} stderr={r.stderr[-500:]!r}"
        except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError, subprocess.CalledProcessError) as e:
            err = repr(e)[:500]
        _installed = False  # runner file may have vanished (e.g. WSL restarted and /tmp was cleared)
        with open(INFRA_LOG, "a") as f:
            f.write(json.dumps({"t": time.time(), "attempt": attempt + 1, "error": err}) + "\n")
        time.sleep(2 * (attempt + 1))
    raise SandboxInfraError(err)
