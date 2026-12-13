"""Count 'real operations' per answer in a Track A eval: file writes + non-comment shell command lines in the parsed
action (heredoc bodies excluded). One-shot: retries = 0 and recovery is not applicable by construction."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from env import extract_script  # noqa: E402
ROOT = Path(__file__).resolve().parents[2]


def ops(script):
    n, in_doc, end = 0, False, None
    for line in script.splitlines():
        s = line.strip()
        if in_doc:
            if s == end:
                in_doc = False
            continue
        if not s or s.startswith("#"):
            continue
        n += 1
        m = re.search(r"<<-?\s*'?\"?(\w+)'?\"?", s)
        if m:
            in_doc, end = True, m.group(1)
    return n


for tag in sys.argv[1:]:
    rows = [json.loads(l) for l in (ROOT / "results/phase6/eval" / tag / "rows.jsonl").open(encoding="utf-8")]
    allc, succ = [], []
    for r in rows:
        for s in r["samples"]:
            sc = extract_script(s["text"] or "")
            if sc is None:
                continue
            k = ops(sc)
            allc.append(k)
            if s["reward"]:
                succ.append(k)
    print(json.dumps({"tag": tag, "valid_actions": len(allc), "mean_ops_valid": round(sum(allc) / max(1, len(allc)), 2),
                      "mean_ops_success": round(sum(succ) / max(1, len(succ)), 2) if succ else None}))
