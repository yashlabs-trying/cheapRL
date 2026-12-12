"""WSL-side sandbox runner (executed by /usr/bin/python3 inside WSL, NOT inside the sandbox).

Reads a JSON job on stdin: {"files": {name: text}, "argv": [...], "timeout": s, "mem_mb": n}
Creates a fresh private directory, then runs argv under bubblewrap with:
  * all namespaces unshared (user, pid, net, ipc, uts, cgroup)  -> no network, own PID space
  * read-only root and /usr (+ /lib /bin symlinks), private /tmp tmpfs, /proc, minimal /dev
  * /work = 64 MiB tmpfs (inputs copied in from a read-only bind) -> bounded disk use, vanishes on exit
  * NO /mnt, /home, /root, /etc (except a minimal passwd-less view) -> no Windows drive, no repos, no creds
  * --clearenv with PATH only, --die-with-parent, --new-session (no TTY injection)
  * prlimit: CPU seconds, address space, max processes, max file size, max open files
Prints a JSON result on stdout and removes the directory.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

job = json.load(sys.stdin)
d = tempfile.mkdtemp(prefix="cheaprl-sbx-")
try:
    for name, text in job["files"].items():
        p = os.path.join(d, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
    t = int(job.get("timeout", 10))
    mem = int(job.get("mem_mb", 512)) * 2**20
    argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/work", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--ro-bind", d, "/in", "--size", str(64 * 2**20), "--tmpfs", "/work", "--chdir", "/work",
            "--remount-ro", "/",
            "/bin/sh", "-c", 'cp -a /in/. /work/ && exec "$@"', "sh",
            "prlimit", f"--cpu={t}", f"--as={mem}", "--nproc=64", f"--fsize={16 * 2**20}", "--nofile=64", "--",
            *job["argv"]]
    t0 = time.time()
    try:
        r = subprocess.run(argv, capture_output=True, timeout=t + 5)
        rc, out, err = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = 124, e.stdout or b"", (e.stderr or b"") + b"\n[sandbox wall timeout]"
    files_after = sum(len(fs) for _, _, fs in os.walk(d))  # host-side input dir (sandbox /work is a tmpfs)
    print(json.dumps({"rc": rc, "stdout": out.decode("utf-8", "replace")[-4000:],
                      "stderr": err.decode("utf-8", "replace")[-2000:], "seconds": round(time.time() - t0, 3),
                      "files_after": files_after}))
finally:
    shutil.rmtree(d, ignore_errors=True)
