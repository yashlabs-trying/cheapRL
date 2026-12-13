"""Failure audit (spec section 18): classify every failed sample of one or more eval tags into F1-F14 using only
OBSERVABLE evidence (the emitted text, the parsed action, the sandbox exit code/output, the verifier's FAIL line).
No private reasoning is inferred. Per-sample primary class (first rule that matches):

  F14 infrastructure  verifier/sandbox produced no verdict ("no final state" / infra error)
  F9  excessive       hit the token limit AND the text repeats itself (a line or block >= 4 times)
  F13 runtime/budget  hit the token limit without repetition (prose or code ran past max_new)
  F4  action format   complete reply but no executable action could be parsed, or a placeholder path (path/to/...)
  F5  comprehension   action ran but failed on the environment: missing file/table/column, tool not installed
                      (sqlite3 CLI, which the system prompt says is absent), SQL typed as shell commands
  F6  planning        action ran and exited non-zero for another reason (wrong command/order/arguments)
  F8  premature stop  action exited 0 but changed nothing in the workspace (only inspected or ran tests)
  F1  capability      action exited 0, changed the workspace, and the verifier rejected the result

Task-level classes (F2 sparse reward, F3 sampling inefficiency, F7 feedback, F10 exploitation, F11 instability,
F12 generalisation) are computed in the report from the signal/training logs, not per sample.
Usage: python audit.py TAG [TAG ...]  -> results/phase6/audit/<TAG>.json
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from env import extract_script  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WRITE_OPS = re.compile(r"(^|[\s;&|])(sed\s+-i|mv|cp|rm|touch|mkdir|tee|git\s+(commit|add|rm|mv|checkout|switch|"
                       r"branch|cherry-pick|revert|reset|merge|tag|restore|stash|rebase|am|apply)|patch|chmod|ln)\b|>"
                       r"|\.write|executescript|execute\(|commit\(\)|json\.dump|open\([^)]*['\"][wa]")
ENV_ERR = re.compile(r"No such file|can't open file|command not found|no such table|no such column|"
                     r"ModuleNotFoundError|not a git repository|pathspec .* did not match|unknown revision")


def repetitive(text: str) -> bool:
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) >= 8]
    if lines and collections.Counter(lines).most_common(1)[0][1] >= 4:
        return True
    tail = text[-1200:]
    for n in (40, 80):
        for i in range(0, max(1, len(tail) - n), 20):
            if tail.count(tail[i:i + n]) >= 4:
                return True
    return False


def classify(s: dict) -> str:
    d, text = s.get("detail") or "", s.get("text") or ""
    if "no final state" in d or "infra" in d.lower():
        return "F14"
    if s.get("truncated"):
        return "F9" if repetitive(text) else "F13"
    script = extract_script(text)
    if not s.get("valid") or script is None:
        return "F4"
    if "path/to/" in script:
        return "F4"
    out = s.get("exec_output") or ""
    m = re.search(r"\[exit code (-?\d+)\]", out)
    rc = int(m.group(1)) if m else 0
    if rc != 0:
        return "F5" if ENV_ERR.search(out) else "F6"
    if "<<'EOF_AGENT_" not in script and not WRITE_OPS.search(script):
        return "F8"
    return "F1"


def main():
    for tag in sys.argv[1:]:
        rows = [json.loads(l) for l in (ROOT / "results/phase6/eval" / tag / "rows.jsonl").open(encoding="utf-8")]
        per, by_cat, examples = collections.Counter(), collections.defaultdict(collections.Counter), {}
        n_fail = n = 0
        for r in rows:
            for s in r["samples"]:
                n += 1
                if s.get("reward"):
                    continue
                n_fail += 1
                c = classify(s)
                per[c] += 1
                by_cat[r["category"]][c] += 1
                examples.setdefault(c, []).append({"id": r["id"], "detail": s.get("detail", "")[:200],
                                                   "exec": (s.get("exec_output") or "")[-200:],
                                                   "text_head": (s.get("text") or "")[:400]})
        out = {"tag": tag, "samples": n, "failed": n_fail,
               "primary": dict(per.most_common()),
               "by_category": {k: dict(v.most_common()) for k, v in sorted(by_cat.items())},
               "examples": {k: v[:3] for k, v in examples.items()}}
        p = ROOT / "results/phase6/audit"
        p.mkdir(parents=True, exist_ok=True)
        (p / f"{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(tag, n_fail, "/", n, dict(per.most_common()))
        for k, v in sorted(by_cat.items()):
            print("  ", k, dict(v.most_common()))


if __name__ == "__main__":
    main()
