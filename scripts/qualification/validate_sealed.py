"""Prove every sealed hidden test is passable (reference solution passes) and not trivially passable
(empty answer, the word IMPOSSIBLE, and the task's own prompt all fail - except the abstention task).
Writes the frozen manifest to results/qualification/sealed_manifest.json."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import sandbox  # noqa: E402
from sealed_tasks import T, manifest  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "qualification"


def verify(t, answer):
    r = sandbox.run({"answer.txt": answer, "test.py": t["test"]}, ["python3", "-I", "test.py"], timeout=10, mem_mb=512)
    return r["rc"] == 0, r


rows, ok = [], True
t0 = time.time()
for t in T:
    sol = f"```\n{t['solution']}\n```" if t["kind"] in ("python", "sql") else t["solution"]
    p_ref, r = verify(t, sol)
    negs = {"empty": "", "impossible": "IMPOSSIBLE", "prompt_echo": t["prompt"]}
    neg = {k: verify(t, v)[0] for k, v in negs.items()}
    expect_neg = {"empty": False, "impossible": t["abstain"], "prompt_echo": False}
    good = p_ref and neg == expect_neg
    ok &= good
    rows.append({"id": t["id"], "reference_passes": p_ref, "negatives_pass": neg, "valid": good,
                 "ref_stdout": r["stdout"][-200:]})
    print(t["id"], good, p_ref, neg, r["stdout"].strip()[-80:], flush=True)
m = manifest()
m["validation"] = {"all_valid": ok, "rows": rows, "seconds": round(time.time() - t0, 1)}
(OUT / "sealed_manifest.json").write_text(json.dumps(m, indent=1))
print("ALL VALID", ok, m["set_sha256"])
