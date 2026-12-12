"""Paired exact McNemar test: before vs after on the held-out test rows of a run JSON."""
import json, math, sys
from common import RESULTS

def mcnemar(name):
    d = json.load(open(RESULTS / f"{name}.json"))
    key = next(k for k in d["before_rows"][0] if k in ("task", "task_id", "id"))
    b = {r[key]: r["ok"] for r in d["before_rows"]}; a = {r[key]: r["ok"] for r in d["after_rows"]}
    g = sum(a[k] and not b[k] for k in a); l = sum(b[k] and not a[k] for k in a); n = g + l
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(g, l) + 1)) / 2 ** n) if n else 1.0
    return {"run": name, "gained": g, "lost": l, "p_two_sided": round(p, 4)}

if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(json.dumps(mcnemar(n)))
