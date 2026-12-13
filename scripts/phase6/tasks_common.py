"""Helpers shared by the Phase 6 task templates."""
from __future__ import annotations

import json
import random
import textwrap

MODS = ["utils", "helpers", "calc", "core", "mathx", "textops", "records", "stats", "tools", "ops", "logic", "shared",
        "common", "lib", "funcs", "kit"]
WORDS = ["alpha", "beta", "gamma", "delta", "omega", "orion", "lyra", "vega", "nova", "atlas", "comet", "ember", "frost",
         "harbor", "iris", "juniper", "kestrel", "lumen", "maple", "nimbus", "onyx", "pixel", "quartz", "raven", "sierra",
         "tango", "umbra", "willow", "zephyr", "cobalt"]
PEOPLE = ["ada", "bob", "cleo", "dan", "eve", "finn", "gus", "hana", "ivan", "jade", "kai", "lena", "mo", "nia", "otto",
          "pia", "quin", "rui", "sara", "tom"]


def dedent(s: str) -> str:
    return textwrap.dedent(s).strip("\n") + "\n"


def heredoc(path: str, content: str) -> str:
    tag = "EOF_CONTENT"
    assert tag not in content
    return f"mkdir -p \"$(dirname '{path}')\"\ncat > '{path}' <<'{tag}'\n{content.rstrip(chr(10))}\n{tag}\n"


def show(*paths: str) -> str:
    return "\n".join(f"echo '$ cat {p}'; cat '{p}'; echo" for p in paths)


def runshow(cmd: str) -> str:
    return f"echo '$ {cmd}'; {cmd} 2>&1 | tail -n 25; echo \"[exit code ${{PIPESTATUS[0]}}]\""


def call_results(mod: str, fn: str, args: list) -> str:
    """Child-process code: call mod.fn(*a) for each a; print JSON [{ok:..}|{exc:name}]."""
    return (f"import json, {mod}\nres = []\nfor a in json.loads({json.dumps(args)!r}):\n"
            f"    try:\n        res.append({{'ok': {mod}.{fn}(*a)}})\n"
            f"    except Exception as e:\n        res.append({{'exc': type(e).__name__}})\n"
            "print(json.dumps(res, sort_keys=True, default=repr))")


def host_results(src: str, fn: str, args: list) -> list:
    ns: dict = {}
    exec(src, ns)  # our own reference code, never model output
    out = []
    for a in args:
        try:
            out.append({"ok": ns[fn](*json.loads(json.dumps(a)))})
        except Exception as e:  # noqa: BLE001
            out.append({"exc": type(e).__name__})
    return json.loads(json.dumps(out, sort_keys=True, default=repr))


def verify_calls(mod: str, fn: str, args: list, expected: list) -> str:
    return (f"got = pyjson({call_results(mod, fn, args)!r})\nexp = {json.dumps(expected)!r}\n"
            f"exp = json.loads(exp)\nbad = [i for i, (g, e) in enumerate(zip(got, exp)) if g != e]\n"
            f"check(len(got) == len(exp) and not bad, '{fn} wrong on hidden case(s) %s' % bad[:3])\n")


def pick(rng: random.Random, pool, k=None):
    return rng.choice(pool) if k is None else rng.sample(pool, k)


class Reject(Exception):
    """Raised by a template when a random draw is degenerate (e.g. the fix would change nothing); bench.py redraws."""
