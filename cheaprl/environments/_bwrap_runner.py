"""Executed by the HOST-side Linux python3 (never inside the sandbox, never imported by cheapRL).

Reads a JSON list of jobs on stdin: [{"files": {relpath: text}, "argv": [...], "limits": {...}}, ...]. Each job gets
its own fresh private directory and its own bubblewrap instance (nothing is shared between jobs):
  * every namespace unshared (user, pid, net, ipc, uts, cgroup): no network, private PID space
  * read-only root; only /usr (+ /lib /bin symlinks) visible; no /mnt, /home, /root, /etc, repositories or creds
  * /work = tmpfs capped in bytes AND inodes (file count), mounted in a private user+mount namespace (no root
    needed), seeded from a read-only bind of the inputs; it disappears with that namespace
  * --clearenv (PATH, HOME, PYTHONDONTWRITEBYTECODE only), --die-with-parent, --new-session
  * prlimit: CPU seconds, address space, processes, file size, open files; plus a host wall-clock timeout
Prints one JSON line (a list of results) and removes every directory in all cases.
"""
import json, os, shutil, subprocess, sys, tempfile, time

MOUNT = 'mount -t tmpfs -o "size=$1,nr_inodes=$2,mode=0700" none "$3" && shift 3 && exec "$@"'


def one(job):
    L = job["limits"]
    d = tempfile.mkdtemp(prefix="cheaprl-sbx-")
    w = tempfile.mkdtemp(prefix="cheaprl-sbx-work-")
    try:
        for name, text in job["files"].items():
            if os.path.isabs(name) or ".." in name.split("/"):
                return {"infra_error": "unsafe file name %r" % name}
            p = os.path.join(d, name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
        t = int(L["timeout_s"])
        bwrap = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                 "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/work", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
                 "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                 "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                 "--ro-bind", d, "/in", "--bind", w, "/work", "--chdir", "/work", "--remount-ro", "/",
                 "/bin/sh", "-c", 'cp -a /in/. /work/ && exec "$@"', "sh",
                 "prlimit", "--cpu=%d" % t, "--as=%d" % (int(L["mem_mb"]) << 20), "--nproc=%d" % int(L["nproc"]),
                 "--fsize=%d" % (int(L["fsize_mb"]) << 20), "--nofile=%d" % int(L["nofile"]), "--", *job["argv"]]
        argv = ["unshare", "-Urm", "sh", "-c", MOUNT, "sh", str(int(L["work_mb"]) << 20), str(int(L["inodes"])), w, *bwrap]
        t0 = time.time()
        try:
            r = subprocess.run(argv, input=job.get("stdin", "").encode(), capture_output=True, timeout=t + 5)
            rc, out, err = r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired as e:
            rc, out, err = 124, e.stdout or b"", (e.stderr or b"") + b"\n[sandbox wall timeout]"
        return {"rc": rc, "stdout": out.decode("utf-8", "replace")[-int(L.get("out_limit", 8000)):],
                "stderr": err.decode("utf-8", "replace")[-4000:], "seconds": round(time.time() - t0, 3)}
    finally:
        shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(w, ignore_errors=True)


print(json.dumps([one(j) for j in json.load(sys.stdin)]))
