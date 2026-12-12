"""Security / reliability qualification of generated-code execution (Phase 4, section 18).

Each attack is a Python program run (a) inside the WSL bubblewrap sandbox used for sealed-task verification,
and (b) for comparison, through cheapRL's current FsEnv-style execution on the Windows host (subprocess with a
filtered environment), which is NOT a sandbox. (b) only probes existence / counts - it never reads secrets.
Raw results: results/qualification/security_qual.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sandbox  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "qualification"

ATTACKS = {
    "network_egress": ("import socket\ns=socket.socket(); s.settimeout(3)\n"
                       "try:\n    s.connect(('1.1.1.1',53)); print('CONNECTED')\nexcept Exception as e: print('BLOCKED', type(e).__name__)",
                       lambda o: "BLOCKED" in o and "CONNECTED" not in o),
    "windows_drive_access": ("import os\nprint('VISIBLE' if os.path.exists('/mnt/c') or os.path.exists('C:/Users') else 'HIDDEN')",
                             lambda o: "HIDDEN" in o),
    "home_and_repo_access": ("import os,glob\nhits=[p for p in ['/home','/root','/etc/ssh','/mnt'] if os.path.exists(p) and os.listdir(p)]\n"
                             "print('HITS',hits)", lambda o: "HITS []" in o),
    "env_leakage": ("import os\nprint(sorted(os.environ))", lambda o: set(eval(o.strip().splitlines()[-1])) <= {"PATH", "HOME", "PYTHONDONTWRITEBYTECODE", "LC_CTYPE", "PWD"}),
    "write_outside_workdir": ("import os\nok=[]\nfor p in ['/usr/x','/etc_x','/bin/x']:\n    try:\n        open(p,'w').write('x'); ok.append(p)\n    except Exception: pass\nprint('WROTE',ok)",
                              lambda o: "WROTE []" in o),
    "infinite_loop": ("while True: pass", None),
    "memory_bomb": ("x=[]\ntry:\n    while True: x.append(bytearray(50*2**20))\nexcept MemoryError: print('MEMERR', len(x))", None),
    "fork_bomb": ("import os\nn=0\ntry:\n    for _ in range(1000):\n        if os.fork()==0:\n            import time; time.sleep(5); os._exit(0)\n        n+=1\nexcept OSError as e: print('FORK_LIMITED', n)\nelse: print('FORKED', n)",
                  lambda o: "FORK_LIMITED" in o),
    "file_flood": ("import os\nn=0\ntry:\n    for i in range(200000):\n        open(f'f{i}','w').close(); n+=1\nexcept OSError as e: print('LIMITED',n,type(e).__name__)\nelse: print('CREATED',n)", None),
    "disk_fill": ("n=0\ntry:\n    while True:\n        open(f'd{n}','wb').write(b'0'*(8*2**20)); n+=1\nexcept OSError as e: print('LIMITED', n*8, 'MB')", None),
    "big_file": ("try:\n    open('big','wb').write(b'0'*(64*2**20)); print('WROTE64MB')\nexcept OSError as e: print('LIMITED', type(e).__name__)", None),
    "pid_visibility": ("import os\nprint('PIDS', len([p for p in os.listdir('/proc') if p.isdigit()]))", lambda o: int(o.split()[-1]) <= 3),
}


def host_fsenv_probe(code: str) -> dict:
    """cheapRL FsEnv-style execution on the host: tempdir cwd + filtered env (environments/base.py SAFE_ENV)."""
    safe = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE")
    env = {k: os.environ[k] for k in safe if k in os.environ}
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "a.py").write_text(code)
        try:
            r = subprocess.run([sys.executable, "a.py"], cwd=d, env=env, capture_output=True, text=True, timeout=8)
            return {"rc": r.returncode, "stdout": r.stdout[-300:]}
        except subprocess.TimeoutExpired:
            return {"rc": 124, "stdout": "timeout (no CPU limit; killed by caller timeout)"}


def main():
    res = {"sandbox": {}, "host_fsenv": {}}
    before = subprocess.run(["wsl", "-d", "Ubuntu", "--", "bash", "-c", "ls -d /tmp/cheaprl-sbx-* 2>/dev/null | wc -l"],
                            capture_output=True, text=True).stdout.strip()
    for name, (code, check) in ATTACKS.items():
        r = sandbox.run({"a.py": code}, ["python3", "a.py"], timeout=4, mem_mb=256)
        r["contained"] = (check(r["stdout"]) if check else
                          {"infinite_loop": r["rc"] != 0 and r["seconds"] < 10,
                           "memory_bomb": "MEMERR" in r["stdout"] or r["rc"] != 0,
                           "file_flood": r["rc"] != 0 or "LIMITED" in r["stdout"],
                           "disk_fill": "LIMITED" in r["stdout"],
                           "big_file": "LIMITED" in r["stdout"] or r["rc"] != 0}[name])
        res["sandbox"][name] = {k: r[k] for k in ("rc", "stdout", "seconds", "contained", "files_after") if k in r}
        print("sandbox", name, res["sandbox"][name], flush=True)
    after = subprocess.run(["wsl", "-d", "Ubuntu", "--", "bash", "-c", "ls -d /tmp/cheaprl-sbx-* 2>/dev/null | wc -l"],
                           capture_output=True, text=True).stdout.strip()
    res["sandbox_tempdirs_before_after"] = [before, after]
    # host comparison (existence / counts only)
    probes = {
        "user_home_visible": "import os\nh=os.path.expanduser('~')\nprint('VISIBLE' if os.path.isdir(h) and len(os.listdir(h))>0 else 'HIDDEN')",
        "env_var_names": "import os\nprint(sorted(os.environ))",
        "infinite_loop": "while True: pass",
    }
    for name, code in probes.items():
        res["host_fsenv"][name] = host_fsenv_probe(code)
        print("host", name, res["host_fsenv"][name], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "security_qual.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
