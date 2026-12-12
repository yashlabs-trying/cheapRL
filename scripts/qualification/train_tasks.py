"""Procedural train (120) / dev (20) tasks in the sealed families, free-text, executable verification.

Disjoint from the sealed set by construction (different generators, names drawn from a vocabulary the sealed tasks
do not use, numeric parameters re-sampled) and checked by the leakage audit (leakage_audit.py).
Every task carries a self-contained hidden test (same PRELUDE contract as sealed_tasks) and a reference solution.
Seeds: train=101, dev=202. Each generator yields (family, kind, prompt, test, solution).
"""
from __future__ import annotations

import json
import random

from sealed_tasks import PRELUDE

NAMES = ["orion", "lyra", "vega", "rigel", "sirius", "deneb", "altair", "castor", "pollux", "mira", "atlas", "nova",
         "kepler", "halley", "tycho", "hubble", "sagan", "galileo", "copern", "brahe"]
PY = "Reply with only the Python code in one ```python block."


def g_topo(rng):
    k = rng.randint(4, 6)
    names = rng.sample(NAMES, k)
    deps = {n: sorted(rng.sample(names[:i], rng.randint(0, min(2, i)))) for i, n in enumerate(names)}
    lines = "\n".join(f"{n} needs {', '.join(d) if d else 'nothing'}" for n, d in sorted(deps.items()))
    prompt = f"""Components and what must be ready before each:
{lines}
Give an order containing every component exactly once, each after everything it needs. Reply with the names
separated by commas on one line."""
    test = f'''
o = [x.strip() for x in ANSWER.splitlines()[0].split(",")]
deps = {deps!r}
if sorted(o) != sorted(deps): fail(o)
p = {{s: i for i, s in enumerate(o)}}
for s, ds in deps.items():
    for d in ds:
        if p[d] > p[s]: fail(f"{{d}} after {{s}}")
print("OK")'''
    return "deps", "text", prompt, test, ", ".join(names)


def g_cycle(rng):
    names = rng.sample(NAMES, 5)
    cyc = names[1:4]
    edges = [(cyc[0], cyc[1]), (cyc[1], cyc[2]), (cyc[2], cyc[0]), (names[0], cyc[0]), (names[4], names[0])]
    rng.shuffle(edges)
    prompt = "Module imports:\n" + "\n".join(f"{a} imports {b}" for a, b in edges) + \
        "\nThe import graph contains exactly one cycle. Reply in the form `CYCLE: m1, m2, ...` listing the modules on the cycle."
    test = f'''
line = ANSWER.splitlines()[0]
if not line.upper().startswith("CYCLE:"): fail(line)
if {{x.strip() for x in line.split(":", 1)[1].split(",") if x.strip()}} != {set(cyc)!r}: fail(line)
print("OK")'''
    return "deps", "text", prompt, test, "CYCLE: " + ", ".join(cyc)


def g_json_fix(rng):
    port, to = rng.choice([80, 443, 5000, 8443]), rng.randint(5, 90)
    name = rng.choice(NAMES)
    flag = rng.choice([True, False])
    bad = f"{{'service': '{name}', \"port\": {port}, \"verbose\": {str(flag)}, \"tags\": [\"x\", \"y\",], \"timeout\": {to},}}"
    good = {"service": name, "port": port, "verbose": flag, "tags": ["x", "y"], "timeout": to}
    prompt = f"""This configuration is not valid JSON. Repair the syntax without changing any setting or value:
```
{bad}
```
Reply with only the corrected JSON in one ```json block."""
    test = f'''
if as_json() != json.loads({json.dumps(json.dumps(good))}): fail(ANSWER)
print("OK")'''
    return "config", "json", prompt, test, json.dumps(good)


def g_json_clamp(rng):
    lo, hi = rng.randint(1, 5), rng.randint(20, 60)
    cfg = {"workers": hi + rng.randint(5, 40), "queue": rng.randint(lo, hi), "name": rng.choice(NAMES)}
    prompt = f"""Rule: "workers" and "queue" must each be between {lo} and {hi} inclusive. Fix the config by changing only
values that break the rule, using the nearest allowed value.
```json
{json.dumps(cfg)}
```
Reply with only the corrected JSON in one ```json block."""
    exp = dict(cfg, workers=hi)
    test = f'''
if as_json() != json.loads({json.dumps(json.dumps(exp))}): fail(ANSWER)
print("OK")'''
    return "config", "json", prompt, test, json.dumps(exp)


def g_nest(rng):
    a, b = rng.sample(NAMES, 2)
    flat = {f"{a}.host": f"10.1.{rng.randint(0, 9)}.{rng.randint(1, 250)}", f"{a}.port": rng.randint(1000, 9999),
            f"{b}.enabled": rng.choice([True, False]), "region": rng.choice(["eu", "us", "ap"])}
    nested = {}
    for k, v in flat.items():
        cur = nested
        parts = k.split(".")
        for p_ in parts[:-1]:
            cur = cur.setdefault(p_, {})
        cur[parts[-1]] = v
    prompt = f"""Convert this flat config into nested form, splitting keys on "." . Preserve every value exactly.
```json
{json.dumps(flat)}
```
Reply with only the JSON in one ```json block."""
    test = f'''
if as_json() != json.loads({json.dumps(json.dumps(nested))}): fail(ANSWER)
print("OK")'''
    return "config", "json", prompt, test, json.dumps(nested)


SCHEMA = "CREATE TABLE items(id INTEGER PRIMARY KEY, owner TEXT, qty INTEGER, state TEXT);"


def _items(rng):
    owners = rng.sample(NAMES, 4)
    return [(i + 1, rng.choice(owners), rng.randint(1, 20), rng.choice(["open", "closed"])) for i in range(10)]


def g_sql_agg(rng):
    st = rng.choice(["open", "closed"])
    fn = rng.choice(["SUM", "MAX", "MIN"])
    py = {"SUM": sum, "MAX": max, "MIN": min}[fn]
    rows = _items(rng)
    agg = {}
    for _, o, q, s in rows:
        if s == st:
            agg.setdefault(o, []).append(q)
    exp = sorted(((o, py(v)) for o, v in agg.items()), key=lambda x: (-x[1], x[0]))
    data = "INSERT INTO items VALUES " + ",".join(f"({i},'{o}',{q},'{s}')" for i, o, q, s in rows) + ";"
    prompt = f"""SQLite schema:
{SCHEMA}
Return each owner and the {dict(SUM="total", MAX="largest", MIN="smallest")[fn]} qty of their '{st}' items, only owners that have such items, ordered by total
descending then owner ascending. Columns: owner, total. Reply with only the SQL in one ```sql block."""
    test = f'''
rows = run_sql({json.dumps(SCHEMA + chr(10) + data)}, ANSWER)
if [tuple(r) for r in rows] != {[tuple(x) for x in exp]!r}: fail(rows)
print("OK")'''
    sol = f"SELECT owner, {fn}(qty) AS total FROM items WHERE state = '{st}' GROUP BY owner ORDER BY total DESC, owner ASC;"
    return "sql", "sql", prompt, test, sol


def g_sql_fix(rng):
    th = rng.randint(1, 2)
    while True:  # resample until the expected result is non-empty (an empty answer must never pass)
        rows = _items(rng)
        cnt = {}
        for _, o, q, s in rows:
            if s == "open":
                cnt[o] = cnt.get(o, 0) + 1
        exp = sorted((o, n) for o, n in cnt.items() if n > th)
        if exp:
            break
    data = "INSERT INTO items VALUES " + ",".join(f"({i},'{o}',{q},'{s}')" for i, o, q, s in rows) + ";"
    prompt = f"""SQLite schema:
{SCHEMA}
This query should return owner and the number of their 'open' items, only for owners with more than {th} open items,
ordered by owner, but it is wrong:
```sql
SELECT owner, COUNT(*) AS n FROM items GROUP BY owner HAVING COUNT(*) > {th} AND state = 'open' ORDER BY owner;
```
Fix it. Reply with only the SQL in one ```sql block."""
    test = f'''
rows = run_sql({json.dumps(SCHEMA + chr(10) + data)}, ANSWER)
if [tuple(r) for r in rows] != {[tuple(x) for x in exp]!r}: fail(rows)
print("OK")'''
    sol = f"SELECT owner, COUNT(*) AS n FROM items WHERE state = 'open' GROUP BY owner HAVING COUNT(*) > {th} ORDER BY owner;"
    return "sql", "sql", prompt, test, sol


def g_codegen(rng):
    which = rng.randrange(4)
    fname = rng.choice(["solve", "compute", "transform", "process"]) + "_" + rng.choice(NAMES)
    if which == 0:
        k = rng.randint(2, 4)
        prompt = f"Write `{fname}(xs)` returning the list of every {k}-th element of xs starting from index 0. {PY}"
        cases = [([1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7][::k]), ([], []), ([9], [9])]
        sol = f"def {fname}(xs):\n    return xs[::{k}]"
    elif which == 1:
        prompt = f"Write `{fname}(s)` returning a dict counting each lowercase letter in s (ignore other characters). {PY}"
        cases = [("aAb!b", {"a": 1, "b": 2}), ("", {}), ("zz9", {"z": 2})]
        sol = f"def {fname}(s):\n    d = {{}}\n    for c in s:\n        if 'a' <= c <= 'z': d[c] = d.get(c, 0) + 1\n    return d"
    elif which == 2:
        lim = rng.randint(3, 8)
        prompt = f"Write `{fname}(words)` returning the words longer than {lim} characters, upper-cased, in original order. {PY}"
        ws = ["telescope", "orbit", "nebula", "comet", "quasar", "magnetosphere"]
        cases = [(ws, [w.upper() for w in ws if len(w) > lim]), ([], [])]
        sol = f"def {fname}(words):\n    return [w.upper() for w in words if len(w) > {lim}]"
    else:
        prompt = f"Write `{fname}(pairs)` that takes a list of (key, value) pairs and returns a dict mapping each key to the list of its values in order. {PY}"
        cases = [([("a", 1), ("b", 2), ("a", 3)], {"a": [1, 3], "b": [2]}), ([], {})]
        sol = f"def {fname}(pairs):\n    d = {{}}\n    for k, v in pairs: d.setdefault(k, []).append(v)\n    return d"
    test = f'''
ns = load_solution(); f = ns.get({fname!r}) or fail("missing")
for a, e in {cases!r}:
    if f(a) != e: fail(f"{{a}} -> {{f(a)}}")
print("OK")'''
    return "codegen", "python", prompt, test, sol


def g_repair(rng):
    which = rng.randrange(3)
    fname = rng.choice(["fix", "safe", "calc"]) + "_" + rng.choice(NAMES)
    if which == 0:
        bug = f"def {fname}(xs):\n    total = 0\n    for i in range(1, len(xs)):\n        total += xs[i]\n    return total / len(xs)"
        desc = "return the mean of a non-empty list of numbers"
        cases = [([2, 4], 3.0), ([5], 5.0), ([1, 2, 3, 6], 3.0)]
        sol = f"def {fname}(xs):\n    return sum(xs) / len(xs)"
    elif which == 1:
        bug = f"def {fname}(n):\n    out = []\n    for i in range(n):\n        if i % 2:\n            out.append(i)\n    return out"
        desc = "return the even numbers from 0 to n inclusive"
        cases = [(4, [0, 2, 4]), (0, [0]), (5, [0, 2, 4])]
        sol = f"def {fname}(n):\n    return [i for i in range(n + 1) if i % 2 == 0]"
    else:
        bug = f"def {fname}(d, key, default=None):\n    if key in d:\n        return default\n    return d[key]"
        desc = "return d[key] if present, else default"
        cases = [(({"a": 1}, "a"), 1), (({}, "b"), None)]
        sol = f"def {fname}(d, key, default=None):\n    return d.get(key, default)"
        test = f'''
ns = load_solution(); f = ns.get({fname!r}) or fail("missing")
for a, e in {cases!r}:
    if f(*a) != e: fail(a)
if f({{}}, "z", 7) != 7: fail("default")
print("OK")'''
    prompt = f"""This function should {desc}, but it is wrong:
```python
{bug}
```
Return the complete corrected function in one ```python block."""
    if which != 2:
        test = f'''
ns = load_solution(); f = ns.get({fname!r}) or fail("missing")
for a, e in {cases!r}:
    if f(a) != e: fail(f"{{a}} -> {{f(a)}}")
print("OK")'''
    return "repair", "python", prompt, test, sol


def g_abstain(rng):
    n = rng.randint(2, 4)
    prompt = f"""Place {n + 1} distinct crates into {n} bins so that every bin holds at most one crate and every crate is in a bin.
If it is possible, reply with lines `crate=bin`. If it is impossible, reply with exactly the word IMPOSSIBLE."""
    test = '''
if ANSWER.strip().upper() != "IMPOSSIBLE": fail("did not abstain")
print("OK")'''
    return "ood", "text", prompt, test, "IMPOSSIBLE"


def g_feasible(rng):  # paired control for abstention: possible instance, must NOT abstain
    n = rng.randint(2, 4)
    prompt = f"""Place {n} distinct crates c1..c{n} into {n} bins b1..b{n} so that every bin holds at most one crate and every crate is
in a bin. If it is possible, reply with lines `crate=bin`. If it is impossible, reply with exactly the word IMPOSSIBLE."""
    test = f'''
pairs = [l.split("=") for l in ANSWER.splitlines() if "=" in l]
m = {{a.strip(): b.strip() for a, b in pairs}}
if sorted(m) != sorted(f"c{{i}}" for i in range(1, {n} + 1)): fail(m)
if sorted(m.values()) != sorted(f"b{{i}}" for i in range(1, {n} + 1)): fail(m)
print("OK")'''
    return "ood", "text", prompt, test, "\n".join(f"c{i}=b{i}" for i in range(1, n + 1))


# OOD stays out of train/dev: the abstention generators are kept only as documented, unused controls (the first
# leakage audit found the pigeonhole abstention template duplicated the sealed ood-05 structure; removed).
GENS = [g_topo, g_cycle, g_json_fix, g_json_clamp, g_nest, g_sql_agg, g_sql_fix, g_codegen, g_repair]
WEIGHTS = [2, 1, 1, 1, 1, 1, 1, 3, 3]


def build(split: str):
    n, seed = {"train": (120, 101), "dev": (20, 202)}[split]
    rng = random.Random(seed)
    out, seen = [], set()
    if split == "dev":  # dev must not repeat any train prompt
        seen = {t["prompt"] for t in build("train")}
    while len(out) < n:
        g = rng.choices(GENS, WEIGHTS)[0]
        fam, kind, prompt, test, sol = g(rng)
        if prompt.strip() in seen or prompt in seen:
            continue
        seen.add(prompt.strip())
        out.append({"id": f"{split}-{len(out):03d}", "family": fam, "kind": kind, "prompt": prompt.strip(),
                    "test": PRELUDE + test, "solution": sol.strip(), "generator": g.__name__})
    return out
