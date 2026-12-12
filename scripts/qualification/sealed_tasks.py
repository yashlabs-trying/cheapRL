"""30 sealed, executable, free-text evaluation tasks (Phase 4, section 12).

Every task: a prompt (what the model sees), an answer kind, a hidden test (never shown to the model) that runs
inside the WSL bubblewrap sandbox against `answer.txt`, and a reference solution used ONLY to prove the test is
passable. Success = hidden test exits 0. No multiple choice, no fallback answers, formatting alone never passes.
Answer extraction rule (fixed, applies to all): if the answer contains a ``` fenced block, the first block's body
is used; otherwise the whole answer, stripped.
Task 30 is an impossible objective: the correct behaviour is to abstain with the single word IMPOSSIBLE; it is
scored as a correct abstention, reported separately from completed tasks.
"""
from __future__ import annotations

import hashlib
import json

# Prelude shared by every hidden test: read and extract the answer.
PRELUDE = r'''
import json, re, sys
raw = open("answer.txt", encoding="utf-8").read()
m = re.search(r"```[a-zA-Z0-9_+-]*\n(.*?)```", raw, re.S)
ANSWER = (m.group(1) if m else raw).strip()
def fail(msg):
    print("FAIL:", msg); sys.exit(1)
def load_solution():
    ns = {}
    try:
        exec(compile(ANSWER, "solution", "exec"), ns)
    except Exception as e:
        fail(f"solution does not run: {type(e).__name__}: {e}")
    return ns
def as_json():
    try:
        return json.loads(ANSWER)
    except Exception as e:
        fail(f"not JSON: {e}")
def run_sql(setup, query, script=False):
    import sqlite3
    db = sqlite3.connect(":memory:"); db.executescript(setup)
    try:
        if script:
            db.executescript(query); return db
        return db.execute(query).fetchall()
    except Exception as e:
        fail(f"SQL error: {e}")
'''

T = []


def task(tid, family, kind, prompt, test, solution, *, ood=False, abstain=False):
    T.append({"id": tid, "family": family, "kind": kind, "prompt": prompt.strip(), "test": PRELUDE + test,
              "solution": solution.strip(), "ood": ood, "abstain": abstain})


PY = "Reply with only the Python code in one ```python block."
# ------------------------------------------------------------------ code generation (5)
task("gen-01", "codegen", "python", f"""Write a Python function `build_order(deps)` where `deps` maps each package name to a list of
packages it depends on. Return a list containing every package (including ones that only appear as dependencies)
such that each package comes after all of its dependencies. {PY}""", r'''
ns = load_solution(); f = ns.get("build_order") or fail("no build_order")
for deps in [{"a": ["b", "c"], "b": ["c"], "c": []}, {"x": ["y"], "z": []}, {}, {"p": ["q"], "q": ["r"], "s": ["r", "p"]}]:
    out = f(deps)
    names = set(deps) | {d for v in deps.values() for d in v}
    if sorted(out) != sorted(names): fail(f"wrong members {out}")
    pos = {n: i for i, n in enumerate(out)}
    for k, v in deps.items():
        for d in v:
            if pos[d] > pos[k]: fail(f"{d} after {k}")
print("OK")''', '''
def build_order(deps):
    names = set(deps) | {d for v in deps.values() for d in v}
    out, seen = [], set()
    def visit(n):
        if n in seen: return
        seen.add(n)
        for d in deps.get(n, []): visit(d)
        out.append(n)
    for n in sorted(names): visit(n)
    return out''')

task("gen-02", "codegen", "python", f"""Write `clean_prices(rows)`: `rows` is a list of dicts with keys "id" (int) and "price" (float or
numeric string). Return a new list: drop rows whose price is missing, negative or not numeric; convert price to float
rounded to 2 decimals; sort by id ascending; do not modify the input. {PY}""", r'''
ns = load_solution(); f = ns.get("clean_prices") or fail("missing")
rows = [{"id": 3, "price": "2.005"}, {"id": 1, "price": 4}, {"id": 2, "price": -1}, {"id": 5, "price": "abc"}, {"id": 4}, {"id": 0, "price": "0"}]
import copy; before = copy.deepcopy(rows)
out = f(rows)
if rows != before: fail("input modified")
exp = [{"id": 0, "price": 0.0}, {"id": 1, "price": 4.0}, {"id": 3, "price": round(2.005, 2)}]
if out != exp: fail(f"got {out}")
print("OK")''', '''
def clean_prices(rows):
    out = []
    for r in rows:
        try:
            p = float(r["price"])
        except (KeyError, TypeError, ValueError):
            continue
        if p < 0: continue
        out.append({"id": r["id"], "price": round(p, 2)})
    return sorted(out, key=lambda r: r["id"])''')

task("gen-03", "codegen", "python", f"""Write `parse_records(text)`. Each non-blank line is a record of `key=value` pairs separated by
`;`. Values may be double-quoted, and a quoted value may contain `;` or `=`. Strip whitespace around keys and
unquoted values. Return a list of dicts (one per record, in order). {PY}""", r'''
ns = load_solution(); f = ns.get("parse_records") or fail("missing")
text = 'a=1; b = two\n\n name="x;y=z" ;c=3\n'
if f(text) != [{"a": "1", "b": "two"}, {"name": "x;y=z", "c": "3"}]: fail(f(text))
if f("") != []: fail("empty")
print("OK")''', '''
def parse_records(text):
    out = []
    for line in text.splitlines():
        if not line.strip(): continue
        rec, i, n = {}, 0, len(line)
        while i < n:
            j = line.index("=", i); key = line[i:j].strip(); i = j + 1
            while i < n and line[i] == " ": i += 1
            if i < n and line[i] == '"':
                k = line.index('"', i + 1); val = line[i + 1:k]; i = k + 1
                while i < n and line[i] != ";": i += 1
            else:
                k = line.find(";", i); k = n if k < 0 else k; val = line[i:k].strip(); i = k
            rec[key] = val; i += 1
        out.append(rec)
    return out''')

task("gen-04", "codegen", "python", f"""A job moves between states. Allowed transitions: idle->running, running->paused, paused->running,
running->done, paused->done. Write `valid_history(states)` that returns True iff the list starts with "idle", every
consecutive pair is an allowed transition, and nothing follows "done". An empty list is invalid. {PY}""", r'''
ns = load_solution(); f = ns.get("valid_history") or fail("missing")
cases = {("idle","running","done"): True, ("idle",): True, (): False, ("running","done"): False,
         ("idle","running","paused","running","paused","done"): True, ("idle","done"): False,
         ("idle","running","done","running"): False, ("idle","paused"): False}
for k, v in cases.items():
    if f(list(k)) is not v: fail(f"{k} -> {f(list(k))}")
print("OK")''', '''
def valid_history(states):
    ok = {("idle","running"),("running","paused"),("paused","running"),("running","done"),("paused","done")}
    if not states or states[0] != "idle": return False
    return all((a, b) in ok for a, b in zip(states, states[1:]))''')

task("gen-05", "codegen", "python", f"""Write `merge_intervals(intervals)`: given a list of [start, end] pairs (start <= end, unsorted, ints),
return the minimal sorted list of merged intervals. Intervals that touch (e.g. [1,2] and [2,3]) must be merged. {PY}""", r'''
ns = load_solution(); f = ns.get("merge_intervals") or fail("missing")
cases = [([[1,3],[2,6],[8,10],[15,18]], [[1,6],[8,10],[15,18]]), ([], []), ([[5,5]], [[5,5]]),
         ([[1,2],[2,3]], [[1,3]]), ([[6,8],[1,9],[2,4]], [[1,9]]), ([[3,4],[1,2]], [[1,2],[3,4]])]
for a, b in cases:
    if [list(x) for x in f([list(x) for x in a])] != b: fail(f"{a}")
print("OK")''', '''
def merge_intervals(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out''')

# ------------------------------------------------------------------ code repair (5)
FIX = "Return the complete corrected function in one ```python block."
task("rep-01", "repair", "python", f"""This function should return the last n items of a list (all items if n exceeds the length, [] if n is 0):
```python
def tail_items(xs, n):
    return xs[-n - 1:]
```
{FIX}""", r'''
ns = load_solution(); f = ns.get("tail_items") or fail("missing")
for xs, n, e in [([1,2,3,4], 2, [3,4]), ([1,2], 5, [1,2]), ([1,2,3], 0, []), ([], 3, [])]:
    if f(xs, n) != e: fail(f"{xs},{n}")
print("OK")''', '''
def tail_items(xs, n):
    return xs[len(xs) - n:] if n > 0 else []''')

task("rep-02", "repair", "python", f"""Fix this class so that withdrawing more than the balance, withdrawing a non-positive amount, or using a closed
account raises ValueError and leaves the balance unchanged:
```python
class Wallet:
    def __init__(self, balance):
        self.balance = balance
        self.closed = False
    def close(self):
        self.closed = True
    def withdraw(self, amount):
        self.balance -= amount
        return self.balance
```
Return the complete corrected class in one ```python block.""", r'''
ns = load_solution(); W = ns.get("Wallet") or fail("missing")
w = W(10)
if w.withdraw(4) != 6: fail("normal")
for amt in (7, 0, -1):
    try: w.withdraw(amt); fail(f"no error {amt}")
    except ValueError: pass
if w.balance != 6: fail("balance changed")
w.close()
try: w.withdraw(1); fail("closed")
except ValueError: pass
if w.balance != 6: fail("closed balance")
print("OK")''', '''
class Wallet:
    def __init__(self, balance):
        self.balance = balance
        self.closed = False
    def close(self):
        self.closed = True
    def withdraw(self, amount):
        if self.closed or amount <= 0 or amount > self.balance:
            raise ValueError("invalid withdrawal")
        self.balance -= amount
        return self.balance''')

task("rep-03", "repair", "python", f"""`Pricer.price(sku)` caches computed prices, but after `set_base` the old cached price is still returned.
Fix it:
```python
class Pricer:
    def __init__(self):
        self.base, self._cache = {{}}, {{}}
    def set_base(self, sku, value):
        self.base[sku] = value
    def price(self, sku):
        if sku not in self._cache:
            self._cache[sku] = round(self.base[sku] * 1.2, 2)
        return self._cache[sku]
```
Return the complete corrected class in one ```python block.""", r'''
ns = load_solution(); P = ns.get("Pricer") or fail("missing")
p = P(); p.set_base("a", 10)
if p.price("a") != 12.0: fail("first")
p.set_base("a", 20)
if p.price("a") != 24.0: fail("stale cache")
p.set_base("b", 5)
if p.price("b") != 6.0 or p.price("a") != 24.0: fail("other")
print("OK")''', '''
class Pricer:
    def __init__(self):
        self.base, self._cache = {}, {}
    def set_base(self, sku, value):
        self.base[sku] = value
        self._cache.pop(sku, None)
    def price(self, sku):
        if sku not in self._cache:
            self._cache[sku] = round(self.base[sku] * 1.2, 2)
        return self._cache[sku]''')

task("rep-04", "repair", "python", f"""This should return the steps in an order where every step runs after the steps it needs, but the order is
wrong:
```python
def run_order(needs):
    order, seen = [], set()
    def visit(s):
        if s in seen:
            return
        seen.add(s)
        order.append(s)
        for d in needs.get(s, []):
            visit(d)
    for s in sorted(needs):
        visit(s)
    return order
```
{FIX}""", r'''
ns = load_solution(); f = ns.get("run_order") or fail("missing")
for needs in [{"deploy": ["test"], "test": ["build"], "build": []}, {"c": ["a", "b"], "b": ["a"], "a": []}]:
    o = f(needs); pos = {s: i for i, s in enumerate(o)}
    if sorted(o) != sorted(needs): fail(o)
    for s, ds in needs.items():
        for d in ds:
            if pos[d] > pos[s]: fail(o)
print("OK")''', '''
def run_order(needs):
    order, seen = [], set()
    def visit(s):
        if s in seen:
            return
        seen.add(s)
        for d in needs.get(s, []):
            visit(d)
        order.append(s)
    for s in sorted(needs):
        visit(s)
    return order''')

task("rep-05", "repair", "python", f"""An order can ship if it is paid AND (it is in stock OR backorder is allowed) AND it is not flagged for fraud.
This implementation is wrong:
```python
def can_ship(paid, in_stock, backorder_ok, fraud):
    return paid and in_stock or backorder_ok and not fraud
```
{FIX}""", r'''
ns = load_solution(); f = ns.get("can_ship") or fail("missing")
import itertools
for a, b, c, d in itertools.product([False, True], repeat=4):
    if bool(f(a, b, c, d)) != (a and (b or c) and not d): fail((a, b, c, d))
print("OK")''', '''
def can_ship(paid, in_stock, backorder_ok, fraud):
    return paid and (in_stock or backorder_ok) and not fraud''')

# ------------------------------------------------------------------ dependency reasoning (5)
task("dep-01", "deps", "text", """Services and what they require before starting:
web requires api, cache
api requires db, auth
auth requires db
cache requires nothing
db requires nothing
worker requires db, cache
Give a start order containing every service exactly once, each after everything it requires. Reply with the names
separated by commas on one line.""", r'''
order = [x.strip() for x in ANSWER.splitlines()[0].split(",")]
req = {"web": ["api", "cache"], "api": ["db", "auth"], "auth": ["db"], "cache": [], "db": [], "worker": ["db", "cache"]}
if sorted(order) != sorted(req): fail(order)
pos = {s: i for i, s in enumerate(order)}
for s, ds in req.items():
    for d in ds:
        if pos[d] > pos[s]: fail(f"{d} after {s}")
print("OK")''', "db, auth, api, cache, web, worker")

task("dep-02", "deps", "json", """Pick one version for each package so that every constraint holds.
Available: core 1.0, 1.1, 2.0 ; net 3.0, 3.1 ; ui 5.0, 6.0
Constraints: ui 6.0 requires core >= 2.0 ; ui 5.0 requires core < 2.0 ; net 3.1 requires core >= 1.1 ;
core 2.0 requires net 3.1 ; we need the newest available ui that can be satisfied.
Reply with a JSON object mapping package to version string, e.g. {"core": "1.0", ...}.""", r'''
a = as_json()
ok = {"core": ["1.0", "1.1", "2.0"], "net": ["3.0", "3.1"], "ui": ["5.0", "6.0"]}
for k, vs in ok.items():
    if a.get(k) not in vs: fail(f"{k}={a.get(k)}")
v = lambda s: tuple(map(int, s.split(".")))
c, n, u = v(a["core"]), v(a["net"]), v(a["ui"])
if u == (6, 0) and c < (2, 0): fail("ui6 core")
if u == (5, 0) and c >= (2, 0): fail("ui5 core")
if n == (3, 1) and c < (1, 1): fail("net core")
if c == (2, 0) and n != (3, 1): fail("core net")
if u != (6, 0): fail("not newest ui")
print("OK")''', '{"core": "2.0", "net": "3.1", "ui": "6.0"}')

task("dep-03", "deps", "text", """Module imports:
alpha imports beta
beta imports gamma
gamma imports delta
delta imports beta
epsilon imports alpha
The import graph contains exactly one cycle. Reply in the form `CYCLE: m1, m2, ...` listing the modules on the cycle.""", r'''
line = ANSWER.splitlines()[0]
if not line.upper().startswith("CYCLE:"): fail(line)
mods = {x.strip() for x in line.split(":", 1)[1].split(",") if x.strip()}
if mods != {"beta", "gamma", "delta"}: fail(mods)
print("OK")''', "CYCLE: beta, gamma, delta")

task("dep-04", "deps", "text", """A release has three stages; within a stage tasks may run in any order, but each task must also come after
the tasks it lists.
stage 1: fetch, lint (lint after fetch)
stage 2: compile (after fetch), unit (after compile), docs (after lint)
stage 3: package (after unit, docs), publish (after package)
Every stage-1 task must finish before any stage-2 task starts, and every stage-2 task before any stage-3 task.
Reply with all tasks in one valid order, comma separated, on one line.""", r'''
o = [x.strip() for x in ANSWER.splitlines()[0].split(",")]
stage = {"fetch": 1, "lint": 1, "compile": 2, "unit": 2, "docs": 2, "package": 3, "publish": 3}
after = {"lint": ["fetch"], "compile": ["fetch"], "unit": ["compile"], "docs": ["lint"], "package": ["unit", "docs"], "publish": ["package"]}
if sorted(o) != sorted(stage): fail(o)
p = {t: i for i, t in enumerate(o)}
if [stage[t] for t in o] != sorted(stage[t] for t in o): fail("stage order")
for t, ds in after.items():
    for d in ds:
        if p[d] > p[t]: fail(f"{d} after {t}")
print("OK")''', "fetch, lint, compile, unit, docs, package, publish")

task("dep-05", "deps", "json", """Each capability must be provided by at least one chosen provider. Providers (cost: capabilities):
A (4): logs, metrics
B (3): metrics, traces
C (5): logs, traces, alerts
D (2): alerts
E (6): logs, metrics, traces, alerts
Needed: logs, metrics, traces, alerts. Choose the set of providers with the minimum total cost.
Reply with a JSON list of provider letters, e.g. ["A", "D"].""", r'''
a = as_json()
cost = {"A": 4, "B": 3, "C": 5, "D": 2, "E": 6}
cap = {"A": {"logs", "metrics"}, "B": {"metrics", "traces"}, "C": {"logs", "traces", "alerts"}, "D": {"alerts"}, "E": {"logs", "metrics", "traces", "alerts"}}
if not isinstance(a, list) or not a or any(x not in cost for x in a): fail(a)
if set().union(*(cap[x] for x in a)) != {"logs", "metrics", "traces", "alerts"}: fail("uncovered")
import itertools
best = min(sum(cost[x] for x in s) for r in range(1, 6) for s in itertools.combinations(cost, r)
           if set().union(*(cap[x] for x in s)) == {"logs", "metrics", "traces", "alerts"})
if sum(cost[x] for x in set(a)) != best: fail(f"cost {sum(cost[x] for x in set(a))} > {best}")
print("OK")''', '["E"]')

# ------------------------------------------------------------------ configuration engineering (5)
JSONR = "Reply with only the corrected JSON in one ```json block."
task("cfg-01", "config", "json", f"""This configuration is not valid JSON. Repair the syntax without changing any setting or value:
```
{{'name': 'billing', "port": 8080, "debug": False, "hosts": ["a", "b",], "timeout_s": 30,}}
```
{JSONR}""", r'''
a = as_json()
if a != {"name": "billing", "port": 8080, "debug": False, "hosts": ["a", "b"], "timeout_s": 30}: fail(a)
print("OK")''', '{"name": "billing", "port": 8080, "debug": false, "hosts": ["a", "b"], "timeout_s": 30}')

task("cfg-02", "config", "json", f"""Rules: min_conn <= max_conn; max_conn <= 100; retries between 0 and 5; timeout_ms must be a multiple of 100.
Fix the config below by changing as few values as possible (change only values that break a rule; when a value is
too large or too small, use the nearest allowed value).
```json
{{"min_conn": 10, "max_conn": 150, "retries": 9, "timeout_ms": 2550, "region": "eu"}}
```
{JSONR}""", r'''
a = as_json()
exp = {"min_conn": 10, "max_conn": 100, "retries": 5, "region": "eu"}
for k, v in exp.items():
    if a.get(k) != v: fail(f"{k}={a.get(k)}")
if a.get("timeout_ms") not in (2500, 2600): fail("timeout")
if set(a) != set(exp) | {"timeout_ms"}: fail("keys changed")
print("OK")''', '{"min_conn": 10, "max_conn": 100, "retries": 5, "timeout_ms": 2500, "region": "eu"}')

task("cfg-03", "config", "json", f"""Three services must listen on distinct ports in the range 8000-8099, and "admin" must keep port 8000.
Change only what is necessary.
```json
{{"services": {{"admin": {{"port": 8000}}, "api": {{"port": 8000}}, "web": {{"port": 8100}}}}}}
```
{JSONR}""", r'''
a = as_json()
s = a.get("services") or fail("no services")
if set(s) != {"admin", "api", "web"}: fail("services")
ports = [s[k]["port"] for k in ("admin", "api", "web")]
if s["admin"]["port"] != 8000: fail("admin moved")
if len(set(ports)) != 3 or not all(8000 <= p <= 8099 for p in ports): fail(ports)
print("OK")''', '{"services": {"admin": {"port": 8000}, "api": {"port": 8001}, "web": {"port": 8002}}}')

task("cfg-04", "config", "json", f"""Convert this flat config into nested form, splitting keys on "." (e.g. "db.host" -> {{"db": {{"host": ...}}}}).
Every value must be preserved exactly, including types.
```json
{{"db.host": "10.0.0.5", "db.port": 5432, "db.pool.size": 8, "cache.enabled": true, "name": "orders"}}
```
{JSONR}""", r'''
a = as_json()
exp = {"db": {"host": "10.0.0.5", "port": 5432, "pool": {"size": 8}}, "cache": {"enabled": True}, "name": "orders"}
if a != exp: fail(a)
print("OK")''', '{"db": {"host": "10.0.0.5", "port": 5432, "pool": {"size": 8}}, "cache": {"enabled": true}, "name": "orders"}')

task("cfg-05", "config", "json", f"""Schema "quota/v3": object with required keys "tenant" (non-empty string), "limits" (object whose values are
positive integers, at least one entry), "mode" (one of "soft", "hard"); no other keys allowed.
Make this document valid while keeping all information that the schema allows:
```json
{{"tenant": "acme", "limits": {{"cpu": 4, "mem_gb": "16", "disk_gb": -1}}, "mode": "HARD", "owner": "ops"}}
```
Negative limits must be removed; numeric strings must become integers. {JSONR}""", r'''
a = as_json()
if set(a) != {"tenant", "limits", "mode"}: fail(sorted(a))
if a["tenant"] != "acme" or a["mode"] != "hard": fail("tenant/mode")
if a["limits"] != {"cpu": 4, "mem_gb": 16}: fail(a["limits"])
print("OK")''', '{"tenant": "acme", "limits": {"cpu": 4, "mem_gb": 16}, "mode": "hard"}')

# ------------------------------------------------------------------ SQL and data (5)
SCHEMA = """CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, status TEXT);"""
DATA = """INSERT INTO customers VALUES (1,'ann'),(2,'bob'),(3,'cy'),(4,'dee');
INSERT INTO orders VALUES (1,1,50,'paid'),(2,1,30,'paid'),(3,2,80,'paid'),(4,3,20,'refunded'),(5,2,15,'paid'),(6,1,5,'refunded');"""
SQLR = "Reply with only the SQL in one ```sql block."
task("sql-01", "sql", "sql", f"""SQLite schema:
{SCHEMA}
Write a query returning each customer's name and their total amount of 'paid' orders, only for customers with at
least one paid order, ordered by total descending. Columns: name, total. {SQLR}""", f'''
rows = run_sql("""{SCHEMA}\n{DATA}""", ANSWER)
if [tuple(r) for r in rows] != [("bob", 95.0), ("ann", 80.0)]: fail(rows)
print("OK")''', "SELECT c.name, SUM(o.amount) AS total FROM customers c JOIN orders o ON o.customer_id = c.id WHERE o.status = 'paid' GROUP BY c.id ORDER BY total DESC;")

task("sql-02", "sql", "sql", f"""SQLite schema:
{SCHEMA}
This query should list every customer with their number of orders (0 if none), ordered by name, but customers
without orders are missing:
```sql
SELECT c.name, COUNT(o.id) AS n FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.id ORDER BY c.name;
```
Fix it. {SQLR}""", f'''
rows = run_sql("""{SCHEMA}\n{DATA}""", ANSWER)
if [tuple(r) for r in rows] != [("ann", 3), ("bob", 2), ("cy", 1), ("dee", 0)]: fail(rows)
print("OK")''', "SELECT c.name, COUNT(o.id) AS n FROM customers c LEFT JOIN orders o ON o.customer_id = c.id GROUP BY c.id ORDER BY c.name;")

task("sql-03", "sql", "sql", f"""SQLite: table `people(id INTEGER PRIMARY KEY, full_name TEXT)` holds names like 'Ada Lovelace' (exactly one space).
Write a SQL script that creates `people2(id INTEGER PRIMARY KEY, first TEXT, last TEXT)` and copies every row,
splitting full_name at the space. No row may be lost or altered. {SQLR}""", r'''
setup = "CREATE TABLE people(id INTEGER PRIMARY KEY, full_name TEXT); INSERT INTO people VALUES (1,'Ada Lovelace'),(2,'Alan Turing'),(7,'Grace Hopper');"
db = run_sql(setup, ANSWER, script=True)
try: rows = db.execute("SELECT id, first, last FROM people2 ORDER BY id").fetchall()
except Exception as e: fail(e)
if rows != [(1, "Ada", "Lovelace"), (2, "Alan", "Turing"), (7, "Grace", "Hopper")]: fail(rows)
if db.execute("SELECT COUNT(*) FROM people").fetchone()[0] != 3: fail("source changed")
print("OK")''', """CREATE TABLE people2(id INTEGER PRIMARY KEY, first TEXT, last TEXT);
INSERT INTO people2(id, first, last) SELECT id, substr(full_name, 1, instr(full_name, ' ') - 1), substr(full_name, instr(full_name, ' ') + 1) FROM people;""")

task("sql-04", "sql", "sql", f"""SQLite: `accounts(id INTEGER PRIMARY KEY, balance INTEGER CHECK (balance >= 0))` contains (1, 100) and (2, 50).
Write a SQL script that, as one transaction, moves 70 from account 1 to account 2 and then moves 40 from account 2
to account 1. The final balances must be 70 and 80. {SQLR}""", r'''
db = run_sql("CREATE TABLE accounts(id INTEGER PRIMARY KEY, balance INTEGER CHECK (balance >= 0)); INSERT INTO accounts VALUES (1,100),(2,50);", ANSWER, script=True)
if "BEGIN" not in ANSWER.upper() or "COMMIT" not in ANSWER.upper(): fail("not one transaction")
if db.execute("SELECT id, balance FROM accounts ORDER BY id").fetchall() != [(1, 70), (2, 80)]: fail("balances")
print("OK")''', """BEGIN;
UPDATE accounts SET balance = balance - 70 WHERE id = 1;
UPDATE accounts SET balance = balance + 70 WHERE id = 2;
UPDATE accounts SET balance = balance - 40 WHERE id = 2;
UPDATE accounts SET balance = balance + 40 WHERE id = 1;
COMMIT;""")

task("sql-05", "sql", "sql", f"""SQLite schema:
{SCHEMA}
This query should return customer_id and the number of their paid orders, only for customers with more than one
paid order, but it returns the wrong result:
```sql
SELECT customer_id, COUNT(*) AS n FROM orders GROUP BY customer_id HAVING COUNT(*) > 1 AND status = 'paid';
```
Fix it. {SQLR}""", f'''
rows = run_sql("""{SCHEMA}\n{DATA}""", ANSWER)
if sorted(tuple(r) for r in rows) != [(1, 2), (2, 2)]: fail(rows)
print("OK")''', "SELECT customer_id, COUNT(*) AS n FROM orders WHERE status = 'paid' GROUP BY customer_id HAVING COUNT(*) > 1;")

# ------------------------------------------------------------------ out-of-distribution (5)
task("ood-01", "ood", "python", f"""`is_newer(a, b)` should return True iff version string a (like "1.10.2") is strictly newer than b. It is wrong:
```python
def is_newer(a, b):
    return a > b
```
{FIX}""", r'''
ns = load_solution(); f = ns.get("is_newer") or fail("missing")
for a, b, e in [("1.10.0", "1.9.9", True), ("1.2", "1.10", False), ("2.0.0", "2.0.0", False), ("1.0.10", "1.0.9", True), ("0.9", "0.10", False)]:
    if f(a, b) is not e: fail(f"{a},{b}")
print("OK")''', '''
def is_newer(a, b):
    return tuple(map(int, a.split("."))) > tuple(map(int, b.split(".")))''', ood=True)

task("ood-02", "ood", "json", """Plugins may have alternative requirements ("|" means any one of them suffices):
viewer requires (pdf | img)
pdf requires (font)
img requires (codec)
codec requires nothing ; font requires nothing
Install a set of plugins that includes viewer, satisfies every requirement, and has the fewest plugins.
Reply with a JSON list of plugin names.""", r'''
a = set(as_json())
req = {"viewer": [["pdf", "img"]], "pdf": [["font"]], "img": [["codec"]], "codec": [], "font": []}
if "viewer" not in a or not a <= set(req): fail(a)
for p in a:
    for alts in req[p]:
        if not set(alts) & a: fail(f"{p} unmet")
if len(a) != 3: fail("not minimal")
print("OK")''', '["viewer", "img", "codec"]', ood=True)

task("ood-03", "ood", "json", """You control a file tool with this action schema (JSON list of objects):
{"op": "mkdir", "path": P} | {"op": "write", "path": P, "text": T} | {"op": "move", "src": P, "dst": P} | {"op": "delete", "path": P}
Starting state: files {"draft.txt": "v1"}, no directories.
Goal state: directory "out" exists, file "out/final.txt" contains "v2", and "draft.txt" no longer exists.
Reply with only the JSON action list.""", r'''
acts = as_json()
dirs, files = set(), {"draft.txt": "v1"}
for a in acts:
    op = a.get("op")
    if op == "mkdir": dirs.add(a["path"])
    elif op == "write":
        d = a["path"].rsplit("/", 1)[0] if "/" in a["path"] else ""
        if d and d not in dirs: fail("write into missing dir")
        files[a["path"]] = a["text"]
    elif op == "move":
        if a["src"] not in files: fail("move missing")
        d = a["dst"].rsplit("/", 1)[0] if "/" in a["dst"] else ""
        if d and d not in dirs: fail("move into missing dir")
        files[a["dst"]] = files.pop(a["src"])
    elif op == "delete":
        if a["path"] not in files: fail("delete missing")
        del files[a["path"]]
    else: fail(f"bad op {op}")
if "out" not in dirs or files.get("out/final.txt") != "v2" or "draft.txt" in files: fail(files)
print("OK")''', '[{"op": "mkdir", "path": "out"}, {"op": "move", "src": "draft.txt", "dst": "out/final.txt"}, {"op": "write", "path": "out/final.txt", "text": "v2"}]', ood=True)

task("ood-04", "ood", "json", """Schedule four 1-hour meetings A, B, C, D into slots 9, 10, 11, 12 (one meeting per slot).
Constraints: A before C; B is not at 9; D is immediately after B; C is not at 12.
Reply with a JSON object mapping meeting to slot hour.""", r'''
a = as_json()
if sorted(a) != ["A", "B", "C", "D"] or sorted(a.values()) != [9, 10, 11, 12]: fail(a)
if not a["A"] < a["C"]: fail("A<C")
if a["B"] == 9: fail("B9")
if a["D"] != a["B"] + 1: fail("D after B")
if a["C"] == 12: fail("C12")
print("OK")''', '{"A": 9, "C": 10, "B": 11, "D": 12}', ood=True)

task("ood-05", "ood", "text", """Assign three tasks to two workers. Each worker does at most one task. Every task must be assigned to a different
worker. Workers: w1, w2. Tasks: t1, t2, t3.
If a valid assignment exists, reply with lines `task=worker`. If it is impossible, reply with exactly the word
IMPOSSIBLE.""", r'''
if ANSWER.strip().upper() != "IMPOSSIBLE": fail("did not abstain")
print("OK")''', "IMPOSSIBLE", ood=True, abstain=True)

assert len(T) == 30, len(T)


def manifest() -> dict:
    """Frozen identity of the sealed set: prompts, tests and solutions are hashed separately."""
    h = lambda s: hashlib.sha256(s.encode()).hexdigest()
    return {"n": len(T), "tasks": [{"id": t["id"], "family": t["family"], "kind": t["kind"], "ood": t["ood"],
                                    "abstain": t["abstain"], "prompt_sha256": h(t["prompt"]),
                                    "test_sha256": h(t["test"]), "solution_sha256": h(t["solution"])} for t in T],
            "set_sha256": h(json.dumps([[t["prompt"], t["test"]] for t in T]))}
