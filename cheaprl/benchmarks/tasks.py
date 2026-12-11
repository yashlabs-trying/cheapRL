"""100 local engineering tasks: 25 families x 4 workload instances.

Each task is a real, self-contained Python program with (a) a reference
implementation, (b) an optimized or bug-fixed implementation, (c) executable
correctness checks, and (d) a timing harness. Nothing is hardcoded: the checks
and timings run in a subprocess against the generated workspace.

Category A: code optimization
Category B: systems performance
Category C: inference-related engineering
Category D: debugging and correctness (baseline fails its checks)
Category E: branching and exploration

The benchmark evaluates the *engine* (environment, build, test reuse) on these
tasks. An agent solution is not assumed; the reference implementations are the
recorded action outcomes. This is stated again in the reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class TaskSpec:
    id: str
    category: str
    family: str
    name: str
    param: int
    slow: str
    fast: str
    setup: str
    checks: str
    bench: str
    threshold: float = 1.5
    baseline_ok: bool = True
    repeats: int = 3

    @property
    def development(self) -> bool:
        return self.param <= 2


FAMILIES: list[dict] = []


def family(category: str, name: str, slow: str, fast: str, setup: str, checks: str,
           bench: str, *, threshold: float = 1.5, baseline_ok: bool = True, repeats: int = 3):
    FAMILIES.append(dict(category=category, name=name, slow=slow, fast=fast, setup=setup,
                         checks=checks, bench=bench, threshold=threshold,
                         baseline_ok=baseline_ok, repeats=repeats))


# ---------------------------------------------------------------- A: code optimization
family("A", "sum_of_squares",
       "def f(n):\n    s = 0\n    for i in range(n + 1):\n        s += i * i\n    return s\n",
       "def f(n):\n    return n * (n + 1) * (2 * n + 1) // 6\n",
       "PARAM = __PARAM__\nn = 6000 * PARAM\n",
       "assert f(0) == 0 and f(10) == 385 and f(100) == 338350\n",
       "f(n)", threshold=3.0)

family("A", "dedupe_order",
       "def f(xs):\n    out = []\n    for x in xs:\n        if x not in out:\n            out.append(x)\n    return out\n",
       "def f(xs):\n    seen = set()\n    out = []\n    for x in xs:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n",
       "PARAM = __PARAM__\nxs = [(i * 37) % (500 * PARAM) for i in range(1500 * PARAM)]\n",
       "assert f([3, 1, 3, 2, 1]) == [3, 1, 2]\nassert f([]) == []\n",
       "f(xs)", threshold=2.0)

family("A", "fibonacci",
       "def f(n):\n    if n < 2:\n        return n\n    return f(n - 1) + f(n - 2)\n",
       "def f(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
       "PARAM = __PARAM__\nn = 20 + 2 * PARAM\n",
       "assert [f(i) for i in range(10)] == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]\n",
       "f(n)", threshold=5.0)

family("A", "string_concat",
       "def f(words):\n    s = ''\n    for w in words:\n        s += w\n    return s\n",
       "def f(words):\n    return ''.join(words)\n",
       "PARAM = __PARAM__\nwords = ['abcde'] * (3000 * PARAM)\n",
       "assert f(['a', 'b', 'c']) == 'abc'\nassert f([]) == ''\n",
       "f(words)", threshold=1.5)

family("A", "count_pairs_sum",
       "def f(xs, target):\n    n = 0\n    for i in range(len(xs)):\n        for j in range(i + 1, len(xs)):\n            if xs[i] + xs[j] == target:\n                n += 1\n    return n\n",
       "def f(xs, target):\n    seen = {}\n    n = 0\n    for x in xs:\n        n += seen.get(target - x, 0)\n        seen[x] = seen.get(x, 0) + 1\n    return n\n",
       "PARAM = __PARAM__\nxs = [(i * 17) % (60 * PARAM) for i in range(300 * PARAM)]\ntarget = 40\n",
       "assert f([1, 2, 3, 4], 5) == 2\nassert f([1, 1, 1], 2) == 3\n",
       "f(xs, target)", threshold=4.0)

# ---------------------------------------------------------------- B: systems performance
family("B", "queue_pop_front",
       "def f(n):\n    q = list(range(n))\n    out = 0\n    while q:\n        out += q.pop(0)\n    return out\n",
       "from collections import deque\n\ndef f(n):\n    q = deque(range(n))\n    out = 0\n    while q:\n        out += q.popleft()\n    return out\n",
       "PARAM = __PARAM__\nn = 4000 * PARAM\n",
       "assert f(0) == 0 and f(5) == 10\n",
       "f(n)", threshold=2.0)

family("B", "lock_contention",
       "import threading\n\ndef f(n, workers=4):\n    lock = threading.Lock()\n    total = [0]\n    def work(k):\n        for _ in range(k):\n            with lock:\n                total[0] += 1\n    ts = [threading.Thread(target=work, args=(n // workers,)) for _ in range(workers)]\n    [t.start() for t in ts]\n    [t.join() for t in ts]\n    return total[0]\n",
       "import threading\n\ndef f(n, workers=4):\n    lock = threading.Lock()\n    total = [0]\n    def work(k):\n        local = 0\n        for _ in range(k):\n            local += 1\n        with lock:\n            total[0] += local\n    ts = [threading.Thread(target=work, args=(n // workers,)) for _ in range(workers)]\n    [t.start() for t in ts]\n    [t.join() for t in ts]\n    return total[0]\n",
       "PARAM = __PARAM__\nn = 8000 * PARAM\n",
       "assert f(4, 4) == 4\nassert f(16, 4) == 16\n",
       "f(n)", threshold=1.5)

family("B", "json_parse_dedup",
       "import json\n\ndef f(texts):\n    return sum(len(json.loads(t)) for t in texts)\n",
       "import json\n\ndef f(texts):\n    cache = {}\n    out = 0\n    for t in texts:\n        if t not in cache:\n            cache[t] = len(json.loads(t))\n        out += cache[t]\n    return out\n",
       "import json\nPARAM = __PARAM__\nbase = json.dumps({str(i): i for i in range(120)})\ntexts = [base] * (500 * PARAM)\n",
       "assert f(['{\\\"a\\\": 1}', '{\\\"a\\\": 1}']) == 2\n",
       "f(texts)", threshold=2.0)

family("B", "deep_vs_shallow_copy",
       "import copy\n\ndef f(data):\n    return copy.deepcopy(data)\n",
       "def f(data):\n    return [dict(d) for d in data]\n",
       "PARAM = __PARAM__\ndata = [{'a': 1, 'b': 'x'} for _ in range(2000 * PARAM)]\n",
       "assert f([{'a': 1}]) == [{'a': 1}]\nassert f([]) == []\n",
       "f(data)", threshold=2.0)

family("B", "chunked_write",
       "import io\n\ndef f(text):\n    buf = io.StringIO()\n    for ch in text:\n        buf.write(ch)\n    return buf.getvalue()\n",
       "import io\n\ndef f(text):\n    buf = io.StringIO()\n    buf.write(text)\n    return buf.getvalue()\n",
       "PARAM = __PARAM__\ntext = 'abcdefghij' * (2000 * PARAM)\n",
       "assert f('abc') == 'abc' and f('') == ''\n",
       "f(text)", threshold=1.5)

# ---------------------------------------------------------------- C: inference engineering
family("C", "matmul",
       "def f(a, b):\n    n, m, p = len(a), len(b), len(b[0])\n    out = [[0.0] * p for _ in range(n)]\n    for i in range(n):\n        for k in range(m):\n            aik = a[i][k]\n            for j in range(p):\n                out[i][j] += aik * b[k][j]\n    return out\n",
       "import numpy as np\n\ndef f(a, b):\n    return np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)\n",
       "PARAM = __PARAM__\nn = 24 * PARAM\na = [[float((i + j) % 7) for j in range(n)] for i in range(n)]\nb = [[float((i * j) % 5) for j in range(n)] for i in range(n)]\n",
       "import numpy as _np\na0 = [[1.0, 2.0], [3.0, 4.0]]\nb0 = [[5.0, 6.0], [7.0, 8.0]]\nassert _np.allclose(_np.asarray(f(a0, b0)), [[19, 22], [43, 50]])\n",
       "f(a, b)", threshold=4.0)

family("C", "tokenize_text",
       "def f(text):\n    out = []\n    cur = ''\n    for ch in text:\n        if ch.isalnum() or ch == '_':\n            cur += ch\n        else:\n            if cur:\n                out.append(cur.lower())\n                cur = ''\n    if cur:\n        out.append(cur.lower())\n    return out\n",
       "import re\n_R = re.compile(r'[A-Za-z0-9_]+')\n\ndef f(text):\n    return [m.group(0).lower() for m in _R.finditer(text)]\n",
       "PARAM = __PARAM__\ntext = ('Alpha beta_1 Gamma, delta! ' * (400 * PARAM))\n",
       "assert f('Hello, world_2!') == ['hello', 'world_2']\n",
       "f(text)", threshold=2.0)

family("C", "kv_cache_copy",
       "def f(steps):\n    cache = {'k': [], 'v': []}\n    for i in range(steps):\n        new = {'k': cache['k'] + [i], 'v': cache['v'] + [i]}\n        cache = new\n    return len(cache['k'])\n",
       "def f(steps):\n    k = []\n    v = []\n    for i in range(steps):\n        k.append(i)\n        v.append(i)\n    return len(k)\n",
       "PARAM = __PARAM__\nsteps = 1200 * PARAM\n",
       "assert f(0) == 0 and f(7) == 7\n",
       "f(steps)", threshold=2.0)

family("C", "batching_overhead",
       "def inner(x):\n    return x * x + 1\n\ndef f(items):\n    return sum(inner(x) for x in items)\n",
       "def f(items):\n    return sum(x * x + 1 for x in items)\n",
       "PARAM = __PARAM__\nitems = list(range(20000 * PARAM))\n",
       "assert f([1, 2, 3]) == 17 and f([]) == 0\n",
       "f(items)", threshold=1.3)

family("C", "softmax",
       "import math\n\ndef f(xs):\n    m = max(xs)\n    ex = []\n    for x in xs:\n        ex.append(math.exp(x - m))\n    s = 0.0\n    for e in ex:\n        s += e\n    return [e / s for e in ex]\n",
       "import numpy as np\n\ndef f(xs):\n    a = np.asarray(xs, dtype=np.float64)\n    e = np.exp(a - a.max())\n    return (e / e.sum()).tolist()\n",
       "PARAM = __PARAM__\nxs = [((i * 13) % 100) / 10.0 for i in range(40000 * PARAM)]\n",
       "out = f([1.0, 2.0, 3.0])\nassert abs(sum(out) - 1.0) < 1e-9\n",
       "f(xs)", threshold=2.0)

# ---------------------------------------------------------------- D: debugging and correctness
family("D", "race_condition",
       "import threading, time\n\ndef f(n, workers=4):\n    total = [0]\n    def work(k):\n        for _ in range(k):\n            v = total[0]\n            time.sleep(0)\n            total[0] = v + 1\n    ts = [threading.Thread(target=work, args=(n // workers,)) for _ in range(workers)]\n    [t.start() for t in ts]\n    [t.join() for t in ts]\n    return total[0]\n",
       "import threading\n\ndef f(n, workers=4):\n    lock = threading.Lock()\n    total = [0]\n    def work(k):\n        for _ in range(k):\n            with lock:\n                total[0] += 1\n    ts = [threading.Thread(target=work, args=(n // workers,)) for _ in range(workers)]\n    [t.start() for t in ts]\n    [t.join() for t in ts]\n    return total[0]\n",
       "PARAM = __PARAM__\nn = 20000 * PARAM\n",
       "assert f(n, 4) == n, (f(n, 4), n)\n",
       "None", threshold=1.0, baseline_ok=False)

family("D", "stale_cache_invalidation",
       "class Store:\n    def __init__(self):\n        self.data = {}\n        self.cache = {}\n    def put(self, k, v):\n        self.data[k] = v\n    def get(self, k):\n        if k not in self.cache:\n            self.cache[k] = self.data[k]\n        return self.cache[k]\n",
       "class Store:\n    def __init__(self):\n        self.data = {}\n        self.cache = {}\n        self.version = {}\n    def put(self, k, v):\n        self.data[k] = v\n        self.version[k] = self.version.get(k, 0) + 1\n    def get(self, k):\n        key = (k, self.version.get(k, 0))\n        if key not in self.cache:\n            self.cache[key] = self.data[k]\n        return self.cache[key]\n",
       "PARAM = __PARAM__\n",
       "s = Store()\ns.put('a', 1)\nassert s.get('a') == 1\ns.put('a', 2)\nassert s.get('a') == 2, 'stale value returned'\n",
       "None", threshold=1.0, baseline_ok=False)

family("D", "state_contamination",
       "TOTAL = [0]\n\nclass Counter:\n    def add(self, x):\n        TOTAL[0] += x\n        return TOTAL[0]\n\ndef make():\n    return Counter()\n\ndef f(x):\n    TOTAL[0] += x\n    return TOTAL[0]\n",
       "class Counter:\n    def __init__(self):\n        self.total = 0\n    def add(self, x):\n        self.total += x\n        return self.total\n\ndef make():\n    return Counter()\n",
       "PARAM = __PARAM__\n",
       "a = make()\nb = make()\nassert a.add(5) == 5\nassert b.add(1) == 1, 'state leaked between runs'\nassert a.add(1) == 6\n",
       "None", threshold=1.0, baseline_ok=False)

family("D", "truncation_on_reopen",
       "def save(path):\n    f = open(path, 'w')\n    f.write('first\\n')\n    g = open(path, 'w')\n    g.write('second\\n')\n    return open(path).read()\n",
       "def save(path):\n    with open(path, 'w') as f:\n        f.write('first\\n')\n    with open(path, 'a') as g:\n        g.write('second\\n')\n    return open(path).read()\n",
       "PARAM = __PARAM__\nimport tempfile, os\npath = os.path.join(tempfile.mkdtemp(), 'log.txt')\n",
       "assert save(path) == 'first\\nsecond\\n', save(path)\n",
       "None", threshold=1.0, baseline_ok=False)

family("D", "version_compare",
       "def newer(a, b):\n    return a > b\n",
       "def newer(a, b):\n    ta = tuple(int(x) for x in a.split('.'))\n    tb = tuple(int(x) for x in b.split('.'))\n    return ta > tb\n",
       "PARAM = __PARAM__\n",
       "assert newer('1.10', '1.9') is True, 'string comparison is not semantic'\nassert newer('2.0', '10.0') is False\n",
       "None", threshold=1.0, baseline_ok=False)

# ---------------------------------------------------------------- E: branching and exploration
family("E", "config_search",
       "def cost(cfg, data):\n    return sum((x % cfg) for x in data) + cfg\n\ndef f(data, candidates):\n    best = None\n    for _ in range(4):\n        for c in candidates:\n            v = cost(c, data)\n            if best is None or v < best[0]:\n                best = (v, c)\n    return best[1]\n",
       "def f(data, candidates):\n    best = None\n    for c in candidates:\n        v = sum((x % c) for x in data) + c\n        if best is None or v < best[0]:\n            best = (v, c)\n    return best[1]\n",
       "PARAM = __PARAM__\ndata = [(i * 7) % (50 * PARAM) for i in range(500 * PARAM)]\ncandidates = [4, 8, 16, 32]\n",
       "assert f([1, 2, 3, 4], [2, 3]) in (2, 3)\n",
       "f(data, candidates)", threshold=2.0)

family("E", "variant_selection",
       "def va(x):\n    return x + 1\n\ndef vb(x):\n    return x + 2 - 1\n\ndef f(xs, rounds):\n    total = 0\n    for _ in range(rounds):\n        for x in xs:\n            total += va(x) + vb(x)\n    return total\n",
       "def va(x):\n    return x + 1\n\ndef vb(x):\n    return x + 1\n\ndef f(xs, rounds):\n    total = 0\n    for x in xs:\n        total += (va(x) + vb(x)) * rounds\n    return total\n",
       "PARAM = __PARAM__\nxs = list(range(400 * PARAM))\nrounds = 60\n",
       "assert f([1, 2], 3) == 30\n",
       "f(xs, rounds)", threshold=2.0)

family("E", "fallback_recovery",
       "def attempt(x):\n    return None if x % 3 == 0 else x * 2\n\ndef f(xs):\n    out = []\n    for x in xs:\n        r = None\n        for _ in range(5):\n            r = attempt(x)\n        out.append(r if r is not None else -1)\n    return out\n",
       "def attempt(x):\n    return None if x % 3 == 0 else x * 2\n\ndef f(xs):\n    out = []\n    for x in xs:\n        r = attempt(x)\n        out.append(r if r is not None else -1)\n    return out\n",
       "PARAM = __PARAM__\nxs = list(range(3000 * PARAM))\n",
       "assert f([0, 1, 3, 4]) == [-1, 2, -1, 8]\n",
       "f(xs)", threshold=2.0)

family("E", "two_sum_sorted",
       "def f(xs, target):\n    for i in range(len(xs)):\n        for j in range(i + 1, len(xs)):\n            if xs[i] + xs[j] == target:\n                return (i, j)\n    return None\n",
       "def f(xs, target):\n    seen = {}\n    for i, x in enumerate(xs):\n        if target - x in seen:\n            return (seen[target - x], i)\n        seen[x] = i\n    return None\n",
       "PARAM = __PARAM__\nxs = list(range(400 * PARAM))\ntarget = 700\n",
       "assert f([1, 2, 3], 5) == (1, 2)\nassert f([1], 2) is None\n",
       "f(xs, target)", threshold=4.0)

family("E", "hill_climb",
       "def objective(x):\n    return (x - 17) ** 2 + 3\n\ndef f(start, steps):\n    x = start\n    for _ in range(steps):\n        a = objective(x - 1)\n        b = objective(x + 1)\n        c = objective(x)\n        if a < c and a <= b:\n            x -= 1\n        elif b < c:\n            x += 1\n        else:\n            break\n    return x\n",
       "def objective(x):\n    return (x - 17) ** 2 + 3\n\ndef f(start, steps):\n    x = start\n    best = objective(x)\n    for _ in range(steps):\n        moved = False\n        for d in (-1, 1):\n            v = objective(x + d)\n            if v < best:\n                x, best, moved = x + d, v, True\n                break\n        if not moved:\n            break\n    return x\n",
       "PARAM = __PARAM__\nstart = 0\nsteps = 400 * PARAM\n",
       "assert f(0, 100) == 17\n",
       "f(start, steps)", threshold=1.2)


def build_tasks(params: tuple[int, ...] = (1, 2, 4, 6)) -> list[TaskSpec]:
    tasks = []
    for fam in FAMILIES:
        for p in params:
            fill = lambda s: s.replace("__PARAM__", str(p))
            tasks.append(TaskSpec(
                id=f"{fam['category']}-{fam['name']}-p{p}",
                category=fam["category"],
                family=fam["name"],
                name=f"{fam['name']} (x{p})",
                param=p,
                slow=fam["slow"],
                fast=fam["fast"],
                setup=fill(fam["setup"]),
                checks=fam["checks"],
                bench=fam["bench"],
                threshold=fam["threshold"],
                baseline_ok=fam["baseline_ok"],
                repeats=fam["repeats"],
            ))
    return tasks


def verify_suite_shape(tasks: list[TaskSpec]) -> dict:
    from collections import Counter
    c = Counter(t.category for t in tasks)
    return {"total": len(tasks), **{k: c[k] for k in sorted(c)},
            "families": len({t.family for t in tasks}),
            "development": sum(1 for t in tasks if t.development)}
