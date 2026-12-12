"""Learnable, executable agent tasks for real-model RL qualification.

Three families, all verified by executing real code (never by keyword match):

  L1 deps    : order modules so every module is built after its dependencies.
               Free-form answer "a,b,c"; verified by a build simulator script
               run in a subprocess.
  L1 config  : a config fails a validator; the agent outputs `key=value`;
               the validator is re-run on the patched config in a subprocess.
  L3 repair  : a tiny repository with one bug. The environment runs the test
               (real subprocess) and shows the failure; the agent applies one
               of four candidate patches (randomized positions); tests run
               again. On failure the agent sees the new output and gets one
               corrective attempt. Success = all tests pass.

Splits are by *template*, not only by instance: every family has disjoint
surface templates (function names, wording, bug variants) for train / dev /
test, so held-out tasks are not paraphrase-identical to training tasks.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

SPLITS = ("train", "dev", "test")


@dataclass
class AgentTask:
    id: str
    family: str
    split: str
    prompt: str                      # user message for step 1
    data: dict = field(default_factory=dict)
    options: list[str] = field(default_factory=list)   # for repair
    correct: Optional[str] = None


def _run(files: dict[str, str], argv: list[str], timeout: float = 20.0) -> tuple[int, str]:
    with tempfile.TemporaryDirectory() as d:
        for name, text in files.items():
            (Path(d) / name).write_text(text, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, *argv], cwd=d, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124, "timeout"
        return r.returncode, (r.stdout + r.stderr)[-600:]


# ---------------------------------------------------------------- L1: dependency order
_DEP_NAMES = {
    "train": ["core", "utils", "db", "api", "cli", "auth", "cache", "web"],
    "dev": ["parser", "lexer", "ast", "codegen", "opt", "vm", "repl", "stdlib"],
    "test": ["kernel", "driver", "net", "fs", "shell", "init", "log", "mem"],
}
_DEP_PHRASES = {
    "train": "{a} depends on {b}",
    "dev": "{a} requires {b}",
    "test": "{a} imports {b}",
}

BUILD_SIM = r'''
import json, sys
spec = json.load(open("spec.json", encoding="utf-8"))
order = [x.strip() for x in open("answer.txt", encoding="utf-8").read().strip().split(",") if x.strip()]
mods = set(spec["deps"])
if sorted(order) != sorted(mods):
    print("FAIL: answer must list every module exactly once"); sys.exit(1)
built = set()
for m in order:
    missing = [d for d in spec["deps"][m] if d not in built]
    if missing:
        print(f"FAIL: {m} built before {missing}"); sys.exit(1)
    built.add(m)
print("OK")
'''


def make_deps(rng: random.Random, split: str, idx: int) -> AgentTask:
    k = rng.choice([3, 4, 4, 5])
    names = rng.sample(_DEP_NAMES[split], k)
    order = names[:]  # a hidden valid order
    deps = {m: [] for m in names}
    for i, m in enumerate(order[1:], 1):
        for d in rng.sample(order[:i], rng.randint(1, min(2, i))):
            deps[m].append(d)
    phrase = _DEP_PHRASES[split]
    rels = [phrase.format(a=a, b=b) for a in names for b in deps[a]]
    rng.shuffle(rels)
    listed = names[:]
    rng.shuffle(listed)
    prompt = (f"Modules: {', '.join(listed)}.\n" + ".\n".join(rels) + ".\n"
              "Give a build order where every module comes after the modules it needs. "
              "Answer with the module names separated by commas, nothing else.")
    return AgentTask(f"deps-{split}-{idx}", "deps", split, prompt, {"deps": deps})


# ---------------------------------------------------------------- L1: config repair
_CFG_RULES = [
    ("batch_size", "must be a power of two between 1 and 64", lambda v: v.isdigit() and 1 <= int(v) <= 64 and (int(v) & (int(v) - 1)) == 0,
     ["48", "100", "0", "96", "24"]),
    ("timeout_s", "must be a whole number of seconds between 1 and 600", lambda v: v.isdigit() and 1 <= int(v) <= 600,
     ["1.5", "-3", "0", "900", "\"ten\""]),
    ("log_level", "must be one of DEBUG, INFO, WARNING, ERROR", lambda v: v.strip('"') in ("DEBUG", "INFO", "WARNING", "ERROR"),
     ["\"VERBOSE\"", "\"info\"", "\"TRACE\"", "\"warn\""]),
    ("workers", "must be an integer between 1 and 16", lambda v: v.isdigit() and 1 <= int(v) <= 16,
     ["0", "32", "-1", "2.5"]),
    ("port", "must be an integer between 1024 and 65535", lambda v: v.isdigit() and 1024 <= int(v) <= 65535,
     ["80", "70000", "22", "0"]),
    ("retries", "must be an integer between 0 and 5", lambda v: v.isdigit() and 0 <= int(v) <= 5,
     ["10", "-2", "7", "1.0"]),
]
_CFG_SPLIT_RULES = {"train": [0, 1, 2, 3, 4, 5], "dev": [0, 1, 2, 3, 4, 5], "test": [0, 1, 2, 3, 4, 5]}
_CFG_WORDING = {
    "train": "The service config fails validation:\n{err}\nConfig:\n{cfg}\nReply with the single fix as key=value.",
    "dev": "Validation error: {err}\nCurrent settings:\n{cfg}\nOutput one corrected line in the form key=value.",
    "test": "Startup aborted because {err}.\nconfig.ini:\n{cfg}\nWhat line fixes it? Answer exactly key=value.",
}
_CFG_VALUES = {"batch_size": "16", "timeout_s": "30", "log_level": "\"INFO\"", "workers": "4", "port": "8080",
               "retries": "3"}

VALIDATOR = r'''
import json, sys
spec = json.load(open("spec.json", encoding="utf-8"))
cfg = dict(spec["cfg"])
ans = open("answer.txt", encoding="utf-8").read().strip().splitlines()
ans = ans[0].strip() if ans else ""
if "=" not in ans:
    print("FAIL: not key=value"); sys.exit(1)
k, v = (x.strip() for x in ans.split("=", 1))
if k != spec["key"]:
    print(f"FAIL: still invalid: {spec['key']}"); sys.exit(1)
cfg[k] = v
RULES = {
 "batch_size": lambda v: v.isdigit() and 1 <= int(v) <= 64 and (int(v) & (int(v) - 1)) == 0,
 "timeout_s": lambda v: v.isdigit() and 1 <= int(v) <= 600,
 "log_level": lambda v: v.strip('"') in ("DEBUG", "INFO", "WARNING", "ERROR"),
 "workers": lambda v: v.isdigit() and 1 <= int(v) <= 16,
 "port": lambda v: v.isdigit() and 1024 <= int(v) <= 65535,
 "retries": lambda v: v.isdigit() and 0 <= int(v) <= 5,
}
bad = [key for key, val in cfg.items() if not RULES[key](val)]
print("OK" if not bad else f"FAIL: {bad}"); sys.exit(0 if not bad else 1)
'''


def make_config(rng: random.Random, split: str, idx: int) -> AgentTask:
    rule_i = rng.choice(_CFG_SPLIT_RULES[split])
    key, text, _ok, bads = _CFG_RULES[rule_i]
    others = [r[0] for r in _CFG_RULES if r[0] != key]
    keys = rng.sample(others, 2) + [key]
    rng.shuffle(keys)
    cfg = {k: _CFG_VALUES[k] for k in keys}
    cfg[key] = rng.choice(bads)
    err = f"{key}={cfg[key]} {text}"
    cfg_txt = "\n".join(f"{k}={v}" for k, v in cfg.items())
    prompt = _CFG_WORDING[split].format(err=err, cfg=cfg_txt)
    return AgentTask(f"config-{split}-{idx}", "config", split, prompt, {"cfg": cfg, "key": key})


# ---------------------------------------------------------------- L3: repair agent
# Each bug: (module source with {fn}, failing-test source, correct patch, distractors)
# Patches are "line N: <code>" replacements applied to mod.py.
_BUGS = [
    dict(name="sum_to_n", src="def {fn}(n):\n    total = 0\n    for i in range(n):\n        total += i\n    return total\n",
         test="from mod import {fn}\nassert {fn}(4) == 10, f'{fn}(4) expected 10 got {{{fn}(4)}}'\nassert {fn}(1) == 1\nprint('OK')\n",
         fix=(3, "    for i in range(n + 1):"), bad=[(3, "    for i in range(n - 1):"), (2, "    total = 1"), (5, "    return total + 1")]),
    dict(name="threshold", src="def {fn}(x, limit):\n    if x > limit:\n        return True\n    return False\n",
         test="from mod import {fn}\nassert {fn}(5, 5) is True, f'{fn}(5, 5) expected True got {{{fn}(5, 5)}}'\nassert {fn}(4, 5) is False\nprint('OK')\n",
         fix=(2, "    if x >= limit:"), bad=[(2, "    if x < limit:"), (3, "        return False"), (4, "    return True")]),
    dict(name="product", src="def {fn}(xs):\n    acc = 0\n    for x in xs:\n        acc *= x\n    return acc\n",
         test="from mod import {fn}\nassert {fn}([2, 3, 4]) == 24, f'{fn}([2, 3, 4]) expected 24 got {{{fn}([2, 3, 4])}}'\nprint('OK')\n",
         fix=(2, "    acc = 1"), bad=[(4, "        acc += x"), (5, "    return acc + 1"), (2, "    acc = -1")]),
    dict(name="ratio", src="def {fn}(part, whole):\n    return whole / part\n",
         test="from mod import {fn}\nassert {fn}(1, 4) == 0.25, f'{fn}(1, 4) expected 0.25 got {{{fn}(1, 4)}}'\nprint('OK')\n",
         fix=(2, "    return part / whole"), bad=[(2, "    return whole // part"), (2, "    return part * whole"), (2, "    return whole - part")]),
    dict(name="last_item", src="def {fn}(xs):\n    return xs[len(xs)]\n",
         test="from mod import {fn}\nassert {fn}([7, 8, 9]) == 9, 'expected 9'\nprint('OK')\n",
         fix=(2, "    return xs[-1]"), bad=[(2, "    return xs[0]"), (2, "    return xs[len(xs) + 1]"), (2, "    return xs[1]")]),
    dict(name="strip_fields", src="def {fn}(line):\n    return line.split(',')\n",
         test="from mod import {fn}\nassert {fn}('a, b') == ['a', 'b'], f'got {{{fn}(\"a, b\")}}'\nprint('OK')\n",
         fix=(2, "    return [p.strip() for p in line.split(',')]"), bad=[(2, "    return line.split(' ')"), (2, "    return line.strip()"), (2, "    return list(line)")]),
    dict(name="mutable_default", src="def {fn}(item, bag=[]):\n    bag.append(item)\n    return bag\n",
         test="from mod import {fn}\n{fn}(1)\nassert {fn}(2) == [2], f'second call expected [2] got {{{fn}(3)}}'\nprint('OK')\n",
         fix=(1, "def {fn}(item, bag=None):\n    bag = [] if bag is None else bag"), bad=[(2, "    bag.insert(0, item)"), (3, "    return list(bag)"), (1, "def {fn}(item, bag=()):")]),
    dict(name="mean", src="def {fn}(xs):\n    return sum(xs) // len(xs)\n",
         test="from mod import {fn}\nassert {fn}([1, 2]) == 1.5, f'{fn}([1, 2]) expected 1.5 got {{{fn}([1, 2])}}'\nprint('OK')\n",
         fix=(2, "    return sum(xs) / len(xs)"), bad=[(2, "    return sum(xs) // (len(xs) + 1)"), (2, "    return max(xs) / len(xs)"), (2, "    return sum(xs) % len(xs)")]),
    dict(name="top_k", src="def {fn}(xs, k):\n    return sorted(xs)[:k]\n",
         test="from mod import {fn}\nassert {fn}([3, 9, 1, 7], 2) == [9, 7], f'expected [9, 7] got {{{fn}([3, 9, 1, 7], 2)}}'\nprint('OK')\n",
         fix=(2, "    return sorted(xs, reverse=True)[:k]"), bad=[(2, "    return sorted(xs)[-k:]"), (2, "    return xs[:k]"), (2, "    return sorted(xs)[:k + 1]")]),
    dict(name="count_upto", src="def {fn}(xs, limit):\n    i = 0\n    while i < len(xs) - 1 and xs[i] <= limit:\n        i += 1\n    return i\n",
         test="from mod import {fn}\nassert {fn}([1, 2, 3], 5) == 3, f'expected 3 got {{{fn}([1, 2, 3], 5)}}'\nprint('OK')\n",
         fix=(3, "    while i < len(xs) and xs[i] <= limit:"), bad=[(3, "    while i < len(xs) - 1 and xs[i] < limit:"), (2, "    i = 1"), (5, "    return i - 1")]),
    dict(name="invalidate", src="class {cls}:\n    def __init__(self):\n        self.data, self.memo = {{}}, {{}}\n    def put(self, k, v):\n        self.data[k] = v\n    def get(self, k):\n        if k not in self.memo:\n            self.memo[k] = self.data[k] * 2\n        return self.memo[k]\n",
         test="from mod import {cls}\nc = {cls}()\nc.put('a', 1)\nc.get('a')\nc.put('a', 5)\nassert c.get('a') == 10, f'stale value {{c.get(\"a\")}}'\nprint('OK')\n",
         fix=(5, "        self.data[k] = v\n        self.memo.pop(k, None)"), bad=[(8, "            self.memo[k] = self.data[k] * 3"), (5, "        self.memo[k] = v"), (7, "        if k in self.memo:")]),
    dict(name="clamp", src="def {fn}(x, lo, hi):\n    if x < lo:\n        return lo\n    if x > hi:\n        return lo\n    return x\n",
         test="from mod import {fn}\nassert {fn}(15, 0, 10) == 10, f'{fn}(15, 0, 10) expected 10 got {{{fn}(15, 0, 10)}}'\nassert {fn}(-1, 0, 10) == 0\nprint('OK')\n",
         fix=(5, "        return hi"), bad=[(3, "        return hi"), (4, "    if x < hi:"), (6, "    return lo")]),
]
# in-distribution held-out: seen bug families, unseen identifiers/option orders;
# out-of-distribution held-out: bug families never trained on (dev: 6-7, test: 8-11)
_BUG_SPLIT = {"train": [0, 1, 2, 3, 4, 5], "dev": [0, 1, 2, 3, 4, 5], "test": [0, 1, 2, 3, 4, 5]}
_BUG_OOD = {"dev": [6, 7], "test": [8, 9, 10, 11]}
_FN_NAMES = {
    "train": ["compute", "helper", "calc", "process", "run_step", "apply"],
    "dev": ["evaluate", "transform", "measure", "handle"],
    "test": ["solve", "derive", "score", "reduce_vals"],
}
_CLS_NAMES = {"train": ["Store", "Registry"], "dev": ["Table", "Index"], "test": ["Cache", "Ledger"]}


def apply_patch(src: str, patch: tuple[int, str]) -> str:
    lines = src.split("\n")
    n, code = patch
    lines[n - 1] = code
    return "\n".join(lines)


def make_repair(rng: random.Random, split: str, idx: int, *, bug_pool: Optional[list[int]] = None) -> AgentTask:
    bug = _BUGS[rng.choice(bug_pool or _BUG_SPLIT[split])]
    fn = rng.choice(_FN_NAMES[split])
    cls = rng.choice(_CLS_NAMES[split])
    fmt = lambda s: s.format(fn=fn, cls=cls)
    src = fmt(bug["src"])
    test = fmt(bug["test"])
    patches = [(bug["fix"][0], fmt(bug["fix"][1]))] + [(n, fmt(c)) for n, c in bug["bad"]]
    order = list(range(4))
    rng.shuffle(order)
    letters = "ABCD"
    options = [patches[i] for i in order]
    correct = letters[order.index(0)]
    numbered = "\n".join(f"{i + 1:>2} | {l}" for i, l in enumerate(src.rstrip("\n").split("\n")))
    data = {"src": src, "test": test, "patches": options}
    return AgentTask(f"repair-{split}-{idx}", "repair", split, numbered, data,
                     options=[f"line {n}: {c.strip()}" for n, c in options], correct=correct)


def rotate_options(task: AgentTask, k: int) -> AgentTask:
    """Same repair task with its 4 options cyclically shifted by k (k=0 returns the task itself).
    Used to make evaluation position-invariant and to stop training from rewarding a letter prior:
    a constant-letter policy is correct in exactly one of the 4 rotations."""
    k %= 4
    if k == 0 or task.family not in ("repair", "repair_ood"):
        return task
    rot = lambda xs: list(xs[k:]) + list(xs[:k])
    data = dict(task.data, patches=rot(task.data["patches"]))
    correct = "ABCD"[("ABCD".index(task.correct) - k) % 4]
    return AgentTask(f"{task.id}@r{k}", task.family, task.split, task.prompt, data,
                     options=rot(task.options), correct=correct)


def repair_observation(task: AgentTask, src: Optional[str] = None) -> tuple[bool, str]:
    rc, out = _run({"mod.py": src if src is not None else task.data["src"], "test_mod.py": task.data["test"]},
                   ["test_mod.py"])
    lines = [l for l in out.strip().splitlines() if l.strip()]
    tail = lines[-1] if lines else ""
    return rc == 0 and "OK" in out, tail[:200]


def repair_prompt(task: AgentTask, observation: str, tried: Optional[list[str]] = None,
                  last_obs: Optional[str] = None) -> str:
    opts = "\n".join(f"{l}) {o}" for l, o in zip("ABCD", task.options))
    text = (f"mod.py:\n{task.prompt}\n\n$ python test_mod.py\n{observation}\n\nCandidate patches:\n{opts}\n")
    if tried:
        text += f"\nYou applied {tried[-1]}. Tests still fail:\n{last_obs}\nChoose a different patch.\n"
    text += "\nReply with the letter of the patch that makes the test pass."
    return text


# ---------------------------------------------------------------- verification
def verify(task: AgentTask, answer: str) -> dict:
    """Execute the agent's answer and return {'ok': bool, 'detail': str, ...}."""
    if task.family == "deps":
        rc, out = _run({"spec.json": json.dumps(task.data), "answer.txt": answer, "sim.py": BUILD_SIM}, ["sim.py"])
        return {"ok": rc == 0, "detail": out.strip()[-120:]}
    if task.family == "config":
        rc, out = _run({"spec.json": json.dumps(task.data), "answer.txt": answer, "val.py": VALIDATOR}, ["val.py"])
        return {"ok": rc == 0, "detail": out.strip()[-120:]}
    if task.family in ("repair", "repair_ood"):
        m = re.search(r"\b([ABCD])\b", answer)
        if not m:
            return {"ok": False, "detail": "no patch selected", "letter": None}
        letter = m.group(1)
        patch = task.data["patches"]["ABCD".index(letter)]
        ok, obs = repair_observation(task, apply_patch(task.data["src"], tuple(patch)))
        return {"ok": ok, "detail": obs, "letter": letter}
    raise ValueError(task.family)


def build_suite(n_per_family: dict[str, int] | None = None, seed: int = 1234) -> dict[str, list[AgentTask]]:
    n_per_family = n_per_family or {"train": 48, "dev": 12, "test": 12}
    rng = random.Random(seed)
    suite = {s: [] for s in SPLITS}
    for split in SPLITS:
        for fam, maker in (("deps", make_deps), ("config", make_config), ("repair", make_repair)):
            for i in range(n_per_family[split]):
                suite[split].append(maker(rng, split, i))
        if split in _BUG_OOD:
            for i in range(n_per_family[split]):
                t = make_repair(rng, split, 1000 + i, bug_pool=_BUG_OOD[split])
                t.family, t.id = "repair_ood", f"repair_ood-{split}-{i}"
                suite[split].append(t)
    return suite
