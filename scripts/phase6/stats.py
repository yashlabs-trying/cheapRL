"""Paired statistics for Phase 6 evaluations (per-task greedy outcomes on the same task set).

  python scripts/phase6/stats.py [--anyk] TAG_A TAG_B [TAG_C ...]   -> pairwise McNemar exact test + paired bootstrap CIs
  (--anyk: per-task outcome = any of the k samples passed, i.e. pass@k; template-cluster bootstrap added)

Wilson 95% CI for each pass rate; exact two-sided McNemar (binomial on discordant pairs); paired bootstrap (10,000
resamples, seed 0) of the pass-rate difference, also stratified by category.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def outcomes(tag, anyk=False):
    """Per-task outcome: greedy success (first sample), or with anyk=True 'any of the k samples succeeded' (pass@k)."""
    rows = [json.loads(l) for l in (ROOT / "results" / "phase6" / "eval" / tag / "rows.jsonl").open()]
    f = (lambda r: any(s["reward"] > 0 for s in r["samples"])) if anyk else (lambda r: r["samples"][0]["reward"] > 0)
    return {r["id"]: (f(r), r["category"], r["template"]) for r in rows}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def bootstrap(a, b, ids, B=10000, seed=0):
    rng = random.Random(seed)
    cats = sorted({a[i][1] for i in ids})
    by = {c: [i for i in ids if a[i][1] == c] for c in cats}
    diffs = []
    for _ in range(B):
        s = [rng.choice(by[c]) for c in cats for _ in by[c]]  # stratified by category
        diffs.append(sum(b[i][0] - a[i][0] for i in s) / len(s))
    diffs.sort()
    return diffs[int(0.025 * B)], diffs[int(0.975 * B) - 1]


def cluster_bootstrap(a, b, ids, B=10000, seed=0):
    """Resample whole TEMPLATES (5 instances each share structure, so tasks are not independent)."""
    rng = random.Random(seed)
    tpl = sorted({a[i][2] for i in ids})
    by = {t: [i for i in ids if a[i][2] == t] for t in tpl}
    diffs = []
    for _ in range(B):
        s = [i for _ in tpl for i in by[rng.choice(tpl)]]
        diffs.append(sum(b[i][0] - a[i][0] for i in s) / len(s))
    diffs.sort()
    return diffs[int(0.025 * B)], diffs[int(0.975 * B) - 1]


def compare(ta, tb, anyk=False):
    a, b = outcomes(ta, anyk), outcomes(tb, anyk)
    ids = sorted(set(a) & set(b))
    ka, kb = sum(a[i][0] for i in ids), sum(b[i][0] for i in ids)
    only_a = sum(a[i][0] and not b[i][0] for i in ids)
    only_b = sum(b[i][0] and not a[i][0] for i in ids)
    lo, hi = bootstrap(a, b, ids)
    return {"a": ta, "b": tb, "n": len(ids), "pass_a": ka, "pass_b": kb,
            "rate_a": ka / len(ids), "rate_b": kb / len(ids), "wilson_a": wilson(ka, len(ids)), "wilson_b": wilson(kb, len(ids)),
            "only_a": only_a, "only_b": only_b, "mcnemar_p": mcnemar_exact(only_a, only_b),
            "diff_b_minus_a": (kb - ka) / len(ids), "bootstrap95": (lo, hi),
            "template_cluster_bootstrap95": cluster_bootstrap(a, b, ids),
            "wins_by_template": sorted({b_[2] for i, b_ in b.items() if i in a and b_[0] and not a[i][0]}),
            "losses_by_template": sorted({a_[2] for i, a_ in a.items() if i in b and a_[0] and not b[i][0]})}


if __name__ == "__main__":
    anyk = "--anyk" in sys.argv
    tags = [t for t in sys.argv[1:] if t != "--anyk"]
    res = [compare(tags[i], tags[j], anyk) for i in range(len(tags)) for j in range(i + 1, len(tags))]
    print(json.dumps(res, indent=1))
