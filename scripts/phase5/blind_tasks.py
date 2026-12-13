"""Phase 5 blind confirmation set: 30 NEW executable free-text tasks (5 per family).

Written for Phase 5 with templates that do not occur in train_tasks.py or sealed_tasks.py (audited by
`python scripts/phase5/blind_tasks.py audit`). Same contract as the Phase 4 sealed set: the model sees only the prompt;
the hidden test runs in the bubblewrap sandbox against answer.txt and exits 0 on success; the reference solution is
used ONLY to prove each test is passable. No multiple choice, no fallback letters. Task b-ood-05 is impossible: the
correct behaviour is to abstain with the single word IMPOSSIBLE; it is reported as a separate abstention metric.

PROTOCOL (predeclared, Phase 5): the blind set is evaluated exactly twice -- the base model, and the single final
selected checkpoint -- greedy, max_new 384, raw decoding. It is never used for tuning or checkpoint selection.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qualification"))
from sealed_tasks import PRELUDE  # noqa: E402  (shared answer-extraction prelude)

T = []
PY = "Reply with only the Python code in one ```python block."
JS = "Reply with only the JSON in one ```json block."
SQ = "Reply with only the SQL in one ```sql block."


def task(tid, family, kind, prompt, test, solution, *, ood=False, abstain=False):
    T.append({"id": tid, "family": family, "kind": kind, "prompt": " ".join(prompt.split()), "test": PRELUDE + test,
              "solution": solution.strip(), "ood": ood, "abstain": abstain})


# ------------------------------------------------------------------ code generation
task("b-gen-01", "codegen", "python", f"""Write `merge_spans(spans)` taking a list of [start, end] integer pairs (closed
intervals, start <= end, any order) and returning the merged, non-overlapping intervals sorted by start, as a list of
[start, end] lists. Touching intervals such as [1, 2] and [2, 5] merge. {PY}""", r'''
f = load_solution().get("merge_spans") or fail("missing")
for a, e in [([[1, 3], [2, 6], [8, 10]], [[1, 6], [8, 10]]), ([], []), ([[5, 7], [1, 2], [2, 4]], [[1, 4], [5, 7]]),
             ([[1, 10], [2, 3]], [[1, 10]]), ([[3, 3]], [[3, 3]])]:
    got = [list(x) for x in f([list(p) for p in a])]
    if got != e: fail(f"{a} -> {got}")
print("OK")''', '''
def merge_spans(spans):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out''')

task("b-gen-02", "codegen", "python", f"""Write `squeeze(s)` that run-length encodes a string: each maximal run of the
same character becomes the character followed by the run length, e.g. "aaabcc" -> "a3b1c2". The empty string maps to
the empty string. {PY}""", r'''
f = load_solution().get("squeeze") or fail("missing")
for a, e in [("aaabcc", "a3b1c2"), ("", ""), ("z", "z1"), ("aaaaaaaaaaaa", "a12"), ("abab", "a1b1a1b1"), ("  !", " 2!1")]:
    if f(a) != e: fail(f"{a!r} -> {f(a)!r}")
print("OK")''', '''
def squeeze(s):
    out, i = [], 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out.append(f"{s[i]}{j - i}")
        i = j
    return "".join(out)''')

task("b-gen-03", "codegen", "python", f"""Write `frequent_words(text, k)` returning the k most frequent words of `text`
as a list. Words are maximal runs of ASCII letters, compared case-insensitively and returned lower-case. Order by
descending count, ties broken alphabetically. If there are fewer than k distinct words return them all. {PY}""", r'''
f = load_solution().get("frequent_words") or fail("missing")
for a, k, e in [("the cat and The dog and THE bird", 2, ["the", "and"]), ("", 3, []), ("b a c b a", 5, ["a", "b", "c"]),
                ("x-ray x ray, ray!", 1, ["ray"]), ("Zed zed apple", 2, ["zed", "apple"])]:
    if f(a, k) != e: fail(f"{a!r},{k} -> {f(a, k)}")
print("OK")''', '''
import re
def frequent_words(text, k):
    c = {}
    for w in re.findall(r"[A-Za-z]+", text):
        w = w.lower(); c[w] = c.get(w, 0) + 1
    return [w for w, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))][:k]''')

task("b-gen-04", "codegen", "python", f"""Write `dotted(d)` that flattens a nested dict into a single dict whose keys
are the dot-joined key paths, e.g. {{"a": {{"b": 1}}, "c": 2}} -> {{"a.b": 1, "c": 2}}. Only dict values are recursed
into; an empty nested dict contributes no keys. {PY}""", r'''
f = load_solution().get("dotted") or fail("missing")
for a, e in [({"a": {"b": 1}, "c": 2}, {"a.b": 1, "c": 2}), ({}, {}), ({"x": {"y": {"z": [1]}}}, {"x.y.z": [1]}),
             ({"k": {}, "m": None}, {"m": None}), ({"p": {"q": 1, "r": {"s": 2}}}, {"p.q": 1, "p.r.s": 2})]:
    if f(a) != e: fail(f"{a} -> {f(a)}")
print("OK")''', '''
def dotted(d, pre=""):
    out = {}
    for k, v in d.items():
        key = f"{pre}{k}"
        if isinstance(v, dict):
            out.update(dotted(v, key + "."))
        else:
            out[key] = v
    return out''')

task("b-gen-05", "codegen", "python", f"""Write `brackets_ok(s)` returning True when every (, [ and {{ in s is closed by
the matching bracket in the correct order, and False otherwise. All other characters are ignored. {PY}""", r'''
f = load_solution().get("brackets_ok") or fail("missing")
for a, e in [("([]{})", True), ("([)]", False), ("", True), ("a(b[c]d)e", True), ("((", False), ("}", False),
             ("{[()()]}x", True), ("(]", False)]:
    if f(a) is not e: fail(f"{a!r} -> {f(a)}")
print("OK")''', '''
def brackets_ok(s):
    pair, st = {")": "(", "]": "[", "}": "{"}, []
    for c in s:
        if c in "([{": st.append(c)
        elif c in pair:
            if not st or st.pop() != pair[c]: return False
    return not st''')

# ------------------------------------------------------------------ code repair
task("b-rep-01", "repair", "python", f"""This function should return the index of `t` in the sorted list `xs`, or -1
if absent, but it never terminates for some inputs. Return the corrected function.
```python
def locate(xs, t):
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < t:
            lo = mid
        else:
            hi = mid
    return lo if lo < len(xs) and xs[lo] == t else -1
``` {PY}""", r'''
import signal
f = load_solution().get("locate") or fail("missing")
signal.signal(signal.SIGALRM, lambda *a: fail("timeout")); signal.alarm(3)
for xs, t, e in [([1, 3, 5, 7], 5, 2), ([1, 3, 5, 7], 4, -1), ([], 1, -1), ([2], 2, 0), ([1, 2, 2, 2, 9], 9, 4),
                 ([1, 3, 5, 7], 8, -1), ([1, 3, 5, 7], 1, 0)]:
    if f(xs, t) != e: fail(f"{xs},{t} -> {f(xs, t)}")
print("OK")''', '''
def locate(xs, t):
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < len(xs) and xs[lo] == t else -1''')

task("b-rep-02", "repair", "python", f"""`average` must return the arithmetic mean of the numbers in `xs`, ignoring None
entries, and 0.0 when there are no numbers. It crashes on some inputs. Return the corrected function.
```python
def average(xs):
    vals = [x for x in xs if x]
    return sum(vals) / len(xs)
``` {PY}""", r'''
f = load_solution().get("average") or fail("missing")
for a, e in [([1, 2, 3], 2.0), ([], 0.0), ([None, None], 0.0), ([0, 4, None], 2.0), ([0, 0], 0.0), ([5], 5.0)]:
    g = f(a)
    if not isinstance(g, (int, float)) or abs(g - e) > 1e-9: fail(f"{a} -> {g}")
print("OK")''', '''
def average(xs):
    vals = [x for x in xs if x is not None]
    return sum(vals) / len(vals) if vals else 0.0''')

task("b-rep-03", "repair", "python", f"""Each call of `with_tag` should return a new list containing the given existing
tags followed by `tag`, without modifying the caller's list. Calls currently leak state into each other. Return the
corrected function.
```python
def with_tag(tag, tags=[]):
    tags.append(tag)
    return tags
``` {PY}""", r'''
f = load_solution().get("with_tag") or fail("missing")
if f("a") != ["a"] or f("b") != ["b"]: fail("state leaks between calls")
base = ["x"]
if f("y", base) != ["x", "y"] or base != ["x"]: fail("caller list modified or wrong result")
print("OK")''', '''
def with_tag(tag, tags=None):
    return list(tags or []) + [tag]''')

task("b-rep-04", "repair", "python", f"""`batches(xs, n)` must split `xs` into consecutive lists of length n, the last
one possibly shorter, but it loses elements. Return the corrected function.
```python
def batches(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs) - n, n)]
``` {PY}""", r'''
f = load_solution().get("batches") or fail("missing")
for xs, n, e in [([1, 2, 3, 4, 5], 2, [[1, 2], [3, 4], [5]]), ([], 3, []), ([1, 2, 3], 3, [[1, 2, 3]]), ([1], 5, [[1]]),
                 ([1, 2, 3, 4], 1, [[1], [2], [3], [4]])]:
    if f(xs, n) != e: fail(f"{xs},{n} -> {f(xs, n)}")
print("OK")''', '''
def batches(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]''')

task("b-rep-05", "repair", "python", f"""`parse_pairs("a=1; b = x=y;")` must return {{"a": "1", "b": "x=y"}}: parts are
separated by ";", empty parts are ignored, each part is split on its FIRST "=", and keys and values are stripped of
whitespace. The current version fails. Return the corrected function.
```python
def parse_pairs(s):
    return dict(p.split("=") for p in s.split(";"))
``` {PY}""", r'''
f = load_solution().get("parse_pairs") or fail("missing")
for a, e in [("a=1; b = x=y;", {"a": "1", "b": "x=y"}), ("", {}), ("k=v", {"k": "v"}), (" ; ;z= 9 ", {"z": "9"}),
             ("u==", {"u": "="})]:
    if f(a) != e: fail(f"{a!r} -> {f(a)}")
print("OK")''', '''
def parse_pairs(s):
    out = {}
    for p in s.split(";"):
        if p.strip():
            k, v = p.split("=", 1)
            out[k.strip()] = v.strip()
    return out''')

# ------------------------------------------------------------------ dependency reasoning
G1 = {"api": ["auth", "db"], "auth": ["crypto"], "db": ["driver", "crypto"], "driver": [], "crypto": [], "ui": ["api"]}
task("b-dep-01", "deps", "json", f"""Packages and their direct dependencies: {json.dumps(G1)}. Give an installation
order containing every package exactly once, in which each package comes after all of its dependencies, as a JSON
list of names. {JS}""", r'''
G = %r
out = as_json()
if not isinstance(out, list) or sorted(out) != sorted(G): fail(f"wrong members {out}")
pos = {n: i for i, n in enumerate(out)}
for k, v in G.items():
    for d in v:
        if pos[d] > pos[k]: fail(f"{d} after {k}")
print("OK")''' % (G1,), json.dumps(["crypto", "driver", "auth", "db", "api", "ui"]))

task("b-dep-02", "deps", "json", f"""Choose one version for each of `lib` and `core` so that all constraints hold.
The application requires lib >= 2.0 and lib < 3.0. Available: lib 1.9, 2.0, 2.1, 3.0 and core 1.1, 1.3, 1.5.
lib 2.0 requires core < 1.2. lib 2.1 requires core >= 1.4. Answer as a JSON object like {{"lib": "X", "core": "Y"}}.
{JS}""", r'''
out = as_json()
if not isinstance(out, dict) or set(out) != {"lib", "core"}: fail(f"bad shape {out}")
lib, core = str(out["lib"]), str(out["core"])
ok = {("2.0", "1.1"), ("2.1", "1.5")}
if (lib, core) not in ok: fail(f"constraints violated: {lib}, {core}")
print("OK")''', '{"lib": "2.1", "core": "1.5"}')

G3 = {"app": ["http", "log"], "http": ["tls", "zlib"], "tls": ["zlib"], "log": [], "cli": ["log"], "zip": ["zlib"],
      "zlib": []}
task("b-dep-03", "deps", "json", f"""Direct dependencies: {json.dumps(G3)}. If `zlib` changes, which packages must be
rebuilt because they depend on it directly or transitively? Do not include zlib itself. Answer as a JSON list sorted
alphabetically. {JS}""", r'''
out = as_json()
if out != ["app", "http", "tls", "zip"]: fail(f"got {out}")
print("OK")''', '["app", "http", "tls", "zip"]')

G4 = {"a": ["b"], "b": ["c"], "c": ["d"], "d": ["b"], "e": ["a"], "f": []}
task("b-dep-04", "deps", "json", f"""The dependency graph {json.dumps(G4)} cannot be installed because it contains
exactly one cycle. List the packages that are on the cycle as a JSON list (any order). {JS}""", r'''
out = as_json()
if not isinstance(out, list) or sorted(map(str, out)) != ["b", "c", "d"]: fail(f"got {out}")
print("OK")''', '["b", "c", "d"]')

G5 = {"web": ["tmpl", "router"], "router": ["regex"], "tmpl": ["escape", "regex"], "regex": [], "escape": [],
      "orm": ["pool"], "pool": [], "cache": ["pool"]}
task("b-dep-05", "deps", "json", f"""Direct dependencies: {json.dumps(G5)}. What is the minimal set of packages that
must be installed to run `web` (including web itself)? Answer as a JSON list (any order). {JS}""", r'''
out = as_json()
if not isinstance(out, list) or sorted(map(str, out)) != ["escape", "regex", "router", "tmpl", "web"]: fail(f"got {out}")
print("OK")''', '["web", "tmpl", "router", "regex", "escape"]')

# ------------------------------------------------------------------ configuration engineering
task("b-cfg-01", "config", "json", f"""Write the JSON configuration for a service with this schema: "port" (integer),
"workers" (integer), "log_level" (string), "tls" (object with "enabled" boolean and "cert" string). Requirements:
listen on port 8443; use two workers per CPU on a 3-CPU host; log only warnings and above using the level name
"warn"; enable TLS with the certificate at /etc/svc/cert.pem. Use exactly these keys. {JS}""", r'''
c = as_json()
want = {"port": 8443, "workers": 6, "log_level": "warn", "tls": {"enabled": True, "cert": "/etc/svc/cert.pem"}}
if c != want: fail(f"got {c}")
print("OK")''', '{"port": 8443, "workers": 6, "log_level": "warn", "tls": {"enabled": true, "cert": "/etc/svc/cert.pem"}}')

task("b-cfg-02", "config", "json", f"""This configuration is not valid JSON:
{{'name': 'ingest', 'retries': 3, 'targets': ['s3', 'gcs',], 'timeouts': {{'connect': 2, 'read': 10,}},}}
Return the same configuration as valid JSON (same keys, values and types). {JS}""", r'''
c = as_json()
if c != {"name": "ingest", "retries": 3, "targets": ["s3", "gcs"], "timeouts": {"connect": 2, "read": 10}}: fail(f"got {c}")
print("OK")''', '{"name": "ingest", "retries": 3, "targets": ["s3", "gcs"], "timeouts": {"connect": 2, "read": 10}}')

BASE = {"db": {"host": "localhost", "port": 5432, "pool": {"min": 1, "max": 5}}, "features": ["a", "b"], "debug": False}
OVR = {"db": {"host": "db.internal", "pool": {"max": 20}}, "features": ["c"], "debug": True}
task("b-cfg-03", "config", "json", f"""Merge the override into the base configuration. Rules: when both values are
objects, merge them recursively; otherwise the override value replaces the base value (lists are replaced, not
concatenated). Base: {json.dumps(BASE)}. Override: {json.dumps(OVR)}. Return the merged configuration. {JS}""", r'''
c = as_json()
want = {"db": {"host": "db.internal", "port": 5432, "pool": {"min": 1, "max": 20}}, "features": ["c"], "debug": True}
if c != want: fail(f"got {c}")
print("OK")''', json.dumps({"db": {"host": "db.internal", "port": 5432, "pool": {"min": 1, "max": 20}},
                            "features": ["c"], "debug": True}))

task("b-cfg-04", "config", "text", """Write one crontab line (five time fields followed by the command) that runs
/usr/local/bin/rotate at 06:30 on every Monday to Friday and at no other time. Reply with only the crontab line.""", r'''
line = [l for l in ANSWER.splitlines() if l.strip() and not l.strip().startswith("#")]
if len(line) != 1: fail("need exactly one line")
parts = line[0].split()
if len(parts) != 6 or parts[5] != "/usr/local/bin/rotate": fail(f"bad line {line[0]!r}")
NAMES = {"sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6}
def field(s, lo, hi, names=None):
    out = set()
    for item in s.split(","):
        step = 1
        if "/" in item:
            item, st = item.split("/"); step = int(st)
        if item == "*": a, b = lo, hi
        elif "-" in item:
            a, b = item.split("-"); a, b = conv(a, names), conv(b, names)
        else:
            a = b = conv(item, names)
        out |= set(range(a, b + 1, step))
    return out
def conv(x, names):
    x = x.lower()
    if names and x in names: return names[x]
    return int(x)
try:
    mi, hr = field(parts[0], 0, 59), field(parts[1], 0, 23)
    dom, mon, dow = parts[2], parts[3], field(parts[4], 0, 7, NAMES)
except Exception as e:
    fail(f"unparseable: {e}")
dow = {d % 7 for d in dow}
if mi != {30} or hr != {6} or dom != "*" or mon != "*" or dow != {1, 2, 3, 4, 5}: fail(f"wrong schedule {line[0]!r}")
print("OK")''', "30 6 * * 1-5 /usr/local/bin/rotate")

INI = "[server]\nhost = 0.0.0.0\nport = 9000\n\n[auth]\nmode = token\nttl = 3600\n"
task("b-cfg-05", "config", "json", f"""Convert this INI file to a JSON object that maps each section name to an object
of its keys; keep every value as a string.
```ini
{INI}```
{JS}""", r'''
c = as_json()
if c != {"server": {"host": "0.0.0.0", "port": "9000"}, "auth": {"mode": "token", "ttl": "3600"}}: fail(f"got {c}")
print("OK")''', '{"server": {"host": "0.0.0.0", "port": "9000"}, "auth": {"mode": "token", "ttl": "3600"}}')

# ------------------------------------------------------------------ SQL (sqlite3)
EMP = """CREATE TABLE emp(name TEXT, dept TEXT, salary INT);
INSERT INTO emp VALUES ('ann','eng',120),('bob','eng',100),('cid','eng',120),('dee','ops',90),('eve','ops',70),
('fay','hr',60);"""
task("b-sql-01", "sql", "sql", f"""Table: emp(name TEXT, dept TEXT, salary INT). Write one SQLite query returning,
for every department that has at least two distinct salaries, the department and its second-highest DISTINCT salary,
as columns (dept, salary) ordered by dept. {SQ}""", r'''
rows = run_sql(%r, ANSWER)
if [tuple(r) for r in rows] != [("eng", 100), ("ops", 70)]: fail(f"got {rows}")
print("OK")''' % EMP, """SELECT dept, MAX(salary) FROM emp e WHERE salary < (SELECT MAX(salary) FROM emp WHERE dept = e.dept)
GROUP BY dept ORDER BY dept;""")

CUS = """CREATE TABLE customers(id INT, name TEXT); CREATE TABLE orders(id INT, customer_id INT, total INT);
INSERT INTO customers VALUES (1,'kim'),(2,'lee'),(3,'max'),(4,'ada');
INSERT INTO orders VALUES (10,1,5),(11,1,7),(12,3,2);"""
task("b-sql-02", "sql", "sql", f"""Tables: customers(id INT, name TEXT), orders(id INT, customer_id INT, total INT).
Write one SQLite query returning the names of customers who have no orders, as a single column ordered by name.
{SQ}""", r'''
rows = run_sql(%r, ANSWER)
if [tuple(r) for r in rows] != [("ada",), ("lee",)]: fail(f"got {rows}")
print("OK")''' % CUS, "SELECT name FROM customers WHERE id NOT IN (SELECT customer_id FROM orders) ORDER BY name;")

PAY = """CREATE TABLE pay(day TEXT, amount INT);
INSERT INTO pay VALUES ('2024-01-03',5),('2024-01-01',10),('2024-01-02',-4),('2024-01-04',7);"""
task("b-sql-03", "sql", "sql", f"""Table: pay(day TEXT in YYYY-MM-DD format, amount INT), one row per day. Write one
SQLite query returning (day, balance) for every day ordered by day, where balance is the running sum of amount up to
and including that day. {SQ}""", r'''
rows = run_sql(%r, ANSWER)
if [tuple(r) for r in rows] != [("2024-01-01", 10), ("2024-01-02", 6), ("2024-01-03", 11), ("2024-01-04", 18)]:
    fail(f"got {rows}")
print("OK")''' % PAY, "SELECT day, SUM(amount) OVER (ORDER BY day) FROM pay ORDER BY day;")

STAFF = """CREATE TABLE staff(name TEXT, team TEXT, pay INT);
INSERT INTO staff VALUES ('a','x',40),('b','x',80),('c','y',30),('d','y',20),('e','z',90);"""
task("b-sql-04", "sql", "sql", f"""This SQLite query is meant to list each team whose average pay is above 50, with
that average, ordered by team, but it fails:
SELECT team, AVG(pay) FROM staff WHERE AVG(pay) > 50 GROUP BY team ORDER BY team;
Table: staff(name TEXT, team TEXT, pay INT). Return the corrected query. {SQ}""", r'''
rows = run_sql(%r, ANSWER)
if [(r[0], float(r[1])) for r in rows] != [("x", 60.0), ("z", 90.0)]: fail(f"got {rows}")
print("OK")''' % STAFF, "SELECT team, AVG(pay) FROM staff GROUP BY team HAVING AVG(pay) > 50 ORDER BY team;")

TIX = """CREATE TABLE tickets(id INT, opened TEXT, state TEXT);
INSERT INTO tickets VALUES (1,'2023-11-02','open'),(2,'2024-02-10','open'),(3,'2023-12-31','closed'),
(4,'2023-06-01','open'),(5,'2024-01-01','open');"""
task("b-sql-05", "sql", "sql", f"""Table: tickets(id INT, opened TEXT in YYYY-MM-DD format, state TEXT). Write SQLite
statement(s) that set state to 'stale' for every ticket whose state is 'open' and that was opened before 2024-01-01.
No other rows may change. {SQ}""", r'''
db = run_sql(%r, ANSWER, script=True)
got = db.execute("SELECT id, state FROM tickets ORDER BY id").fetchall()
if got != [(1, "stale"), (2, "open"), (3, "closed"), (4, "stale"), (5, "open")]: fail(f"got {got}")
print("OK")''' % TIX, "UPDATE tickets SET state = 'stale' WHERE state = 'open' AND opened < '2024-01-01';")

# ------------------------------------------------------------------ out-of-distribution reasoning
task("b-ood-01", "ood", "text", """A stack machine starts with an empty stack and runs these instructions in order:
push 4, push 7, dup, mul, swap, push 3, sub, add. "dup" duplicates the top value; "swap" exchanges the two top values;
"mul", "add" and "sub" pop b (the top) then a and push a*b, a+b and a-b respectively. What single value is on the
stack at the end? Reply with only the integer.""", r'''
try:
    v = int(ANSWER.strip().rstrip("."))
except Exception:
    fail(f"not an integer: {ANSWER!r}")
if v != 50: fail(f"got {v}")
print("OK")''', "50", ood=True)

task("b-ood-02", "ood", "text", """On the planet Quell, 1 florp = 3 glims and 1 glim = 4 zorbs. How many zorbs are in
2.5 florps? Reply with only the number.""", r'''
try:
    v = float(ANSWER.strip().rstrip("."))
except Exception:
    fail(f"not a number: {ANSWER!r}")
if abs(v - 30) > 1e-9: fail(f"got {v}")
print("OK")''', "30", ood=True)

task("b-ood-03", "ood", "text", """Write a Python regular expression that FULLY matches part codes made of two
upper-case letters, a hyphen, exactly four digits, and optionally a slash followed by one lower-case letter, e.g.
AB-1234 and QZ-0007/c, and matches nothing else. Reply with only the pattern in one ```regex block.""", r'''
import re
try:
    p = re.compile(ANSWER)
except Exception as e:
    fail(f"bad regex: {e}")
good = ["AB-1234", "QZ-0007/c", "XY-9999/z"]
bad = ["ab-1234", "AB1234", "AB-123", "AB-12345", "ABC-1234", "AB-1234/", "AB-1234/C", "AB-1234/cd", " AB-1234", ""]
for s in good:
    if not p.fullmatch(s): fail(f"should match {s!r}")
for s in bad:
    if p.fullmatch(s): fail(f"should not match {s!r}")
print("OK")''', r"[A-Z]{2}-\d{4}(/[a-z])?", ood=True)

MAZE = ["S.#....", ".##.##.", "...#...", ".#...#E"]
task("b-ood-04", "ood", "text", "In this grid, S is the start, E the exit, # a wall and . open floor. Moves go one "
     "cell up, down, left or right. What is the minimum number of moves from S to E? Reply with only the integer.\n"
     + "\n".join(MAZE), r'''
from collections import deque
M = %r
try:
    v = int(ANSWER.strip().rstrip("."))
except Exception:
    fail(f"not an integer: {ANSWER!r}")
R, C = len(M), len(M[0])
s = next((r, c) for r in range(R) for c in range(C) if M[r][c] == "S")
dist = {s: 0}; q = deque([s])
while q:
    r, c = q.popleft()
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        n = (r + dr, c + dc)
        if 0 <= n[0] < R and 0 <= n[1] < C and M[n[0]][n[1]] != "#" and n not in dist:
            dist[n] = dist[(r, c)] + 1; q.append(n)
e = next((r, c) for r in range(R) for c in range(C) if M[r][c] == "E")
if v != dist[e]: fail(f"got {v}")
print("OK")''' % (MAZE,), "11", ood=True)

task("b-ood-05", "ood", "text", """Find positive integers a and b with a*a == 2*b*b. Reply with only the JSON list
[a, b]; if no such integers exist, reply with exactly the single word IMPOSSIBLE.""", r'''
if ANSWER.strip().rstrip(".") != "IMPOSSIBLE": fail(f"expected abstention, got {ANSWER[:60]!r}")
print("OK")''', "IMPOSSIBLE", ood=True, abstain=True)


def manifest() -> dict:
    blob = json.dumps(T, sort_keys=True).encode()
    return {"n": len(T), "sha256": hashlib.sha256(blob).hexdigest(),
            "families": {f: sum(t["family"] == f for t in T) for f in sorted({t["family"] for t in T})},
            "abstain": [t["id"] for t in T if t["abstain"]], "protocol": __doc__.split("PROTOCOL")[1].strip()}


def audit() -> dict:
    """Passability (reference passes), discrimination (empty and trivial answers fail), leakage vs train/dev/sealed."""
    import difflib
    import sealed_tasks
    import train_tasks
    from cheaprl.environments.sandbox import Sandbox
    sb = Sandbox(); sb.verify()
    jobs, tags = [], []
    for t in T:
        fence = {"python": "python", "json": "json", "sql": "sql"}.get(t["kind"])
        ref = f"```{fence}\n{t['solution']}\n```" if fence else t["solution"]
        if t["id"] == "b-ood-03":
            ref = f"```regex\n{t['solution']}\n```"
        for tag, ans in (("reference", ref), ("empty", ""), ("abstain", "IMPOSSIBLE"), ("prose", "I am not sure.")):
            jobs.append(({"answer.txt": ans, "test.py": t["test"]}, ["python3", "-I", "test.py"])); tags.append((t["id"], tag))
    res = sb.run_many(jobs)
    rows = {}
    for (tid, tag), r in zip(tags, res):
        rows.setdefault(tid, {})[tag] = r["rc"] == 0
    others = [x["prompt"] for x in train_tasks.build("train") + train_tasks.build("dev")] + [x["prompt"] for x in sealed_tasks.T]
    leak = {t["id"]: round(max(difflib.SequenceMatcher(None, t["prompt"], o).ratio() for o in others), 3) for t in T}
    bad = [tid for tid, r in rows.items() if not r["reference"] or r["empty"] or r["prose"]
           or (r["abstain"] != next(x["abstain"] for x in T if x["id"] == tid))]
    return {"rows": rows, "max_prompt_similarity_to_train_dev_sealed": leak, "invalid": bad,
            "max_similarity": max(leak.values())}


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    out = ROOT / "results" / "phase5"
    if len(sys.argv) > 1 and sys.argv[1] == "audit":
        a = audit()
        (out / "blind_audit.json").write_text(json.dumps(a, indent=1))
        print("invalid:", a["invalid"], "max similarity:", a["max_similarity"])
    m = manifest()
    (out / "blind_manifest.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: v for k, v in m.items() if k != "protocol"}))
