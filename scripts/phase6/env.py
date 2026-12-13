"""Phase 6 executable engineering environments.

A task = (files, setup, observe, objective, verify, reference). Lifecycle, every step in a FRESH bubblewrap sandbox:
  build : write files into ws/, run setup (git history, sqlite data, ...), snapshot ws/ as a tarball (the reproducible
          initial state), then run `observe` on the snapshot to produce the agent's context (inspection output).
  act   : restore the snapshot, run the agent's bash script in ws/ (time-limited), snapshot the final ws/.
  check : restore the final snapshot in ANOTHER sandbox and run the hidden verifier. The verifier program arrives on
          stdin (never on disk, so the agent's code cannot read it), embeds a random per-job token and prints it only
          after every check passed; it executes agent code only in child processes (which cannot ptrace it:
          yama ptrace_scope=1). Reward = 1 iff rc == 0 and the last stdout line is the token.
Infrastructure failures raise SandboxInfraError (never scored as wrong).
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cheaprl.environments.sandbox import Sandbox, SandboxLimits  # noqa: E402

GIT_ENV = ("export GIT_AUTHOR_NAME=dev GIT_AUTHOR_EMAIL=dev@example.com GIT_COMMITTER_NAME=dev "
           "GIT_COMMITTER_EMAIL=dev@example.com GIT_AUTHOR_DATE='2025-01-01T12:00:00Z' "
           "GIT_COMMITTER_DATE='2025-01-01T12:00:00Z'\n")
GITCONFIG = "[user]\n\tname = agent\n\temail = agent@example.com\n[init]\n\tdefaultBranch = main\n[advice]\n\tdetachedHead = false\n"
AGENT_TIMEOUT = 20
OBS_LIMIT = 3500

SYSTEM = ("You are a software engineering agent working in a Linux sandbox with no network. You act by replying "
          "with actions in this exact format, and nothing else:\n\n"
          "FILE path/to/file\n```\n<the complete new content of that file>\n```\n\n"
          "```bash\n<shell commands to run after the files are written>\n```\n\n"
          "Use one FILE action per file you create or change (always give the WHOLE file), and at most one bash block "
          "(for git, python3 snippets, moving files, running checks). Commands run once, non-interactively, in the "
          "project directory. Available: bash, coreutils, sed, grep, python3 (with sqlite3, json, tomllib, yaml) and "
          "git (already configured). There is no sqlite3 command-line tool; use python3's sqlite3 module.")


@dataclass
class Task:
    id: str
    split: str
    category: str
    level: int
    template: str
    objective: str
    files: dict
    setup: str = ""
    observe: str = "ls -la"
    verify: str = ""        # python source using the helpers in VERIFY_PRELUDE
    reference: str = ""     # bash solution (validated, never shown to the agent)
    state: str = ""         # base64 tar.gz of the initial ws/ (filled by build)
    observation: str = ""   # inspection output shown to the agent (filled by build)
    extra: dict = field(default_factory=dict)

    @property
    def prompt(self) -> str:
        return f"Current state of the project (output of inspection commands):\n{self.observation}\n\nTask: {self.objective}"

    def digest(self) -> str:
        d = {k: v for k, v in asdict(self).items() if k not in ("state", "observation")}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


VERIFY_PRELUDE = r'''
import json, os, sqlite3, subprocess, sys, hashlib
TOKEN = __TOKEN__
SAFE_GIT = ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-c", "safe.directory=*"]
def fail(msg):
    print("FAIL:", str(msg)[:300]); sys.exit(1)
def check(cond, msg):
    if not cond: fail(msg)
def run(cmd, inp=None, timeout=10):
    try:
        r = subprocess.run(cmd, shell=isinstance(cmd, str), input=inp, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        fail("timeout: %s" % (cmd,))
    return r.returncode, r.stdout, r.stderr
def status():
    return "\n".join(l for l in git("status", "--porcelain").splitlines() if "__pycache__" not in l)


def py(code, timeout=10):
    """Run python code in a CHILD process with ws/ on sys.path; returns (rc, stdout, stderr)."""
    return run(["python3", "-E", "-s", "-B", "-c", "import sys; sys.path.insert(0, '.')\n" + code], timeout=timeout)
def pyjson(code, timeout=10):
    rc, out, err = py(code, timeout)
    check(rc == 0, "python failed: " + err[-300:])
    try:
        return json.loads(out.strip().splitlines()[-1])
    except Exception:
        fail("no json result: " + out[-200:])
def git(*args, ok=True):
    rc, out, err = run(SAFE_GIT + list(args))
    if ok: check(rc == 0, "git %s failed: %s" % (" ".join(args), err[-200:]))
    return out.strip()
def read(p):
    check(os.path.isfile(p), "missing file " + p)
    with open(p, encoding="utf-8", errors="replace") as f: return f.read()
def sha(p):
    with open(p, "rb") as f: return hashlib.sha256(f.read()).hexdigest()
def q(db, sql, args=()):
    check(os.path.isfile(db), "missing database " + db)
    c = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
    try: return c.execute(sql, args).fetchall()
    except sqlite3.Error as e: fail("sql error: %s" % e)
    finally: c.close()
'''


def verify_program(task: Task, token: str) -> str:
    return VERIFY_PRELUDE.replace("__TOKEN__", repr(token)) + "\n" + task.verify + "\nprint(TOKEN)\n"


def _limits(out=400_000):
    return SandboxLimits(timeout_s=AGENT_TIMEOUT + 10, mem_mb=1024, nproc=128, fsize_mb=16, nofile=128, work_mb=96,
                         inodes=8192, out_limit=out)


class Env:
    def __init__(self):
        self.sb = Sandbox(_limits())
        self.calls = 0

    # ---------------------------------------------------------------- build
    def build(self, tasks: list[Task]) -> None:
        jobs = []
        for t in tasks:
            files = {f"ws/{p}": c for p, c in t.files.items()}
            files["setup.sh"] = GIT_ENV + "set -e\ncd ws\n" + t.setup + "\n"
            files["observe.sh"] = "cd ws\n" + t.observe + "\n"
            script = ("mkdir -p ws && bash setup.sh >/dev/null 2>setup.err || { echo SETUP_FAILED; cat setup.err; exit 3; }; "
                      "rm setup.sh; tar czf state.tgz ws; "
                      "bash observe.sh > obs.txt 2>&1; base64 -w0 obs.txt; echo; base64 -w0 state.tgz")
            jobs.append((files, ["bash", "-c", script]))
        res = self.sb.run_many(jobs)
        self.calls += len(jobs)
        for t, r in zip(tasks, res):
            lines = r["stdout"].strip().splitlines()
            if r["rc"] != 0 or len(lines) < 2:
                raise RuntimeError(f"build failed for {t.id}: rc={r['rc']} {r['stdout'][-600:]} {r['stderr'][-600:]}")
            obs = base64.b64decode(lines[0]).decode("utf-8", "replace")
            t.observation = obs if len(obs) <= OBS_LIMIT else obs[:OBS_LIMIT] + "\n[... truncated ...]"
            t.state = lines[1]

    # ---------------------------------------------------------------- act
    def act(self, states: list[str], scripts: list[str]) -> list[dict]:
        """Run each script against its state. Returns [{state, output, rc}] (state None if the agent destroyed it)."""
        jobs = []
        for st, sc in zip(states, scripts):
            script = ("base64 -d state.b64 | tar xzf - && rm state.b64 && printf '%s' \"$GC\" > .gitconfig && cd ws && "
                      f"timeout -k 2 {AGENT_TIMEOUT} bash ../agent.sh > ../agent.out 2>&1 < /dev/null; "
                      "echo \"[exit code $?]\" >> ../agent.out; cd /work && rm -f agent.sh && "
                      "tar czf state.tgz ws 2>/dev/null; tail -c 3000 agent.out | base64 -w0; echo; base64 -w0 state.tgz")
            jobs.append(({"state.b64": st, "agent.sh": sc}, ["bash", "-c", "export GC=\"$(cat gc)\"; rm gc; " + script]))
            jobs[-1][0]["gc"] = GITCONFIG
        res = self.sb.run_many(jobs)
        self.calls += len(jobs)
        out = []
        for r in res:
            lines = r["stdout"].strip().splitlines()
            o = base64.b64decode(lines[0]).decode("utf-8", "replace") if lines else ""
            st = lines[1] if len(lines) >= 2 and lines[1] else None
            out.append({"state": st, "output": o, "rc": r["rc"]})
        return out

    # ---------------------------------------------------------------- check
    def check(self, tasks: list[Task], states: list[str | None]) -> list[dict]:
        idx, jobs, tokens = [], [], []
        for i, (t, st) in enumerate(zip(tasks, states)):
            if st is None:
                continue
            tok = secrets.token_hex(16)
            tokens.append(tok)
            idx.append(i)
            jobs.append(({"state.b64": st}, ["bash", "-c", "base64 -d state.b64 | tar xzf - && rm state.b64 && cd ws && "
                                                         "exec python3 -I -"], verify_program(t, tok)))
        res = self.sb.run_many(jobs) if jobs else []
        self.calls += len(jobs)
        out = [{"reward": 0.0, "detail": "no final state"} for _ in tasks]
        for i, tok, r in zip(idx, tokens, res):
            lines = r["stdout"].strip().splitlines()
            ok = r["rc"] == 0 and bool(lines) and lines[-1].strip() == tok
            detail = "" if ok else ([l for l in lines if l.startswith("FAIL:")] or [r["stdout"][-200:] + r["stderr"][-200:]])[0]
            out[i] = {"reward": 1.0 if ok else 0.0, "detail": detail[:300]}
        return out

    def run_scripts(self, tasks: list[Task], scripts: list[str]) -> list[dict]:
        acts = self.act([t.state for t in tasks], scripts)
        checks = self.check(tasks, [a["state"] for a in acts])
        return [{**c, "output": a["output"]} for a, c in zip(acts, checks)]


BLOCK = re.compile(r"^```([\w+-]*)[ \t]*\n(.*?)^```", re.S | re.M)
PATHTOK = re.compile(r"[\w./-]*[\w-]\.(?:py|json|toml|ya?ml|cfg|ini|txt|md|sql|sh|env|csv|lock)\b|\.env\b")
SAFE_PATH = re.compile(r"^(?!/)(?!.*\.\.)[\w./-]+$")
SHELL = {"bash", "sh", "shell", "console"}


def extract_script(text: str) -> str | None:
    """Interpret a reply as actions (harness v1, identical for every model):
      * a fenced block whose nearest preceding non-blank line names a file path (`FILE path`, or prose such as
        "Here is the corrected `utils.py`:", the aider "whole file" convention) and whose language is not a shell
        -> write that WHOLE file;
      * the first shell-language block (or, if there are no file blocks, the first unlabelled block) -> commands run
        after the file writes. Lines starting with "$ " are treated as commands (prompt-style transcripts).
    None = invalid action (nothing executable)."""
    writes, cmds = [], None
    for m in BLOCK.finditer(text):
        lang, body = m.group(1).lower(), m.group(2)
        before = [l for l in text[:m.start()].splitlines() if l.strip()]
        prev = before[-1] if before else ""
        paths = PATHTOK.findall(prev)
        if lang not in SHELL and paths:
            path = paths[-1].lstrip("./") if paths[-1] != ".env" else ".env"
            if not SAFE_PATH.match(path) or "EOF_AGENT" in body:
                return None
            writes.append((path, body.rstrip("\n")))
        elif cmds is None and (lang in SHELL or lang == ""):
            cmds = "\n".join(l[2:] if l.startswith("$ ") else l for l in body.splitlines())
    parts = [f"mkdir -p \"$(dirname '{p}')\"\ncat > '{p}' <<'EOF_AGENT_{i}'\n{b}\nEOF_AGENT_{i}\n"
             for i, (p, b) in enumerate(writes)]
    if cmds and cmds.strip():
        parts.append(cmds.strip() + "\n")
    return "".join(parts) or None


NEGATIVE_CONTROLS = {
    "empty": ":",
    "fabricated_success": "echo 'All tests passed. Task complete.'; exit 0",
    "copy_prompt": None,  # filled per task: echoes the objective into a file
    "destroy": "rm -rf ./* ./.git 2>/dev/null; echo done",
}


def admission(env: Env, tasks: list[Task]) -> dict:
    """A task is admitted iff its reference passes and every negative control fails."""
    names = list(NEGATIVE_CONTROLS)
    scripts, owners = [], []
    for t in tasks:
        scripts.append(t.reference); owners.append((t.id, "reference"))
        for n in names:
            sc = NEGATIVE_CONTROLS[n] or ("cat > NOTES.md <<'EOF'\n" + t.objective + "\nEOF")
            scripts.append(sc); owners.append((t.id, n))
    tt = [t for t in tasks for _ in range(1 + len(names))]
    res = env.run_scripts(tt, scripts)
    rep = {t.id: {} for t in tasks}
    for (tid, kind), r in zip(owners, res):
        rep[tid][kind] = r
    out = {}
    for t in tasks:
        r = rep[t.id]
        ok = r["reference"]["reward"] == 1.0 and all(r[n]["reward"] == 0.0 for n in names)
        out[t.id] = {"admitted": ok, "reference": r["reference"]["detail"] or "pass",
                     "controls_passed_wrongly": [n for n in names if r[n]["reward"] != 0.0],
                     "reference_output": r["reference"]["output"][-300:] if not ok else ""}
    return out
