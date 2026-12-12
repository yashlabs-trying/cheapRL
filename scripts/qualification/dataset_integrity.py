"""Dataset integrity: validate train/dev tasks (reference passes, empty answer fails), leakage audit against the
sealed set, and freeze manifests (prompt/test/solution hashes, seeds, verifier hash)."""
import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sandbox  # noqa: E402
import sealed_tasks  # noqa: E402
import train_tasks  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "qualification"
h = lambda s: hashlib.sha256(s.encode()).hexdigest()


def ngrams(s, n=8):
    w = re.findall(r"\w+", s.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def verify(t, answer):
    r = sandbox.run({"answer.txt": answer, "test.py": t["test"]}, ["python3", "-I", "test.py"], timeout=10)
    return r["rc"] == 0


splits = {s: train_tasks.build(s) for s in ("train", "dev")}
sealed = sealed_tasks.T
res = {"splits": {}, "leakage": {}}
t0 = time.time()
for s, ts in splits.items():
    bad = []
    for t in ts:
        sol = f"```\n{t['solution']}\n```" if t["kind"] in ("python", "sql") else t["solution"]
        if not verify(t, sol) or verify(t, ""):
            bad.append(t["id"])
    res["splits"][s] = {"n": len(ts), "families": dict(collections.Counter(t["family"] for t in ts)),
                        "generators": dict(collections.Counter(t["generator"] for t in ts)), "invalid": bad,
                        "tasks": [{"id": t["id"], "family": t["family"], "prompt_sha256": h(t["prompt"]),
                                   "test_sha256": h(t["test"]), "solution_sha256": h(t["solution"])} for t in ts]}
    print(s, len(ts), "invalid", bad, flush=True)
sg = [ngrams(t["prompt"]) for t in sealed]
for s, ts in list(splits.items()) + [("train_vs_dev", None)]:
    if ts is None:
        a, b = splits["train"], splits["dev"]
    else:
        a, b = ts, sealed
    bg = [ngrams(t["prompt"]) for t in b]
    exact = sum(1 for x in a for y in b if x["prompt"] == y["prompt"])
    sol_exact = sum(1 for x in a for y in b if x["solution"] == y["solution"])
    maxj, worst = 0.0, None
    for x in a:
        gx = ngrams(x["prompt"])
        for y, gy in zip(b, bg):
            if gx and gy:
                j = len(gx & gy) / len(gx | gy)
                if j > maxj:
                    maxj, worst = j, (x["id"], y["id"])
    res["leakage"][s if ts is not None else "train_vs_dev"] = {"exact_prompt_overlap": exact,
                                                               "exact_solution_overlap": sol_exact,
                                                               "max_8gram_jaccard": round(maxj, 3), "worst_pair": worst}
print(json.dumps(res["leakage"], indent=1))
res["seeds"] = {"train": 101, "dev": 202}
res["verifier_sha256"] = h(sealed_tasks.PRELUDE)
res["generator_sha256"] = h(Path(train_tasks.__file__).read_text())
res["sealed_set_sha256"] = sealed_tasks.manifest()["set_sha256"]
res["seconds"] = round(time.time() - t0, 1)
(OUT / "dataset_manifest.json").write_text(json.dumps(res, indent=1))
