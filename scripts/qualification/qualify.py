"""Single entry point for the Phase 4 qualification suite.

  python scripts/qualification/qualify.py smoke        # ~3 min: math (fp64), sandbox attacks, sealed validation, 2-task cache bench
  python scripts/qualification/qualify.py quick        # smoke + dataset integrity + cache adversarial + 1 KV config + 1 attention profile
  python scripts/qualification/qualify.py full         # every component benchmark, e2e comparison, scheduling, vLLM (WSL)
  python scripts/qualification/qualify.py component NAME   # math|security|sealed|dataset|cache_adv|cache|kv|attention|sched|vllm|eval|e2e|verl
  python scripts/qualification/qualify.py extended-learning [--seeds 0,1,2] [--steps 200]  # resumable GRPO runs + evals
  python scripts/qualification/qualify.py resume       # re-run the extended-learning plan; each run resumes from its checkpoint
  python scripts/qualification/qualify.py report       # regenerate results/qualification/tables.md from raw results

One heavyweight process runs at a time. Every component writes raw results under results/qualification/.
TRL steps use competitors/.venv-trl; vLLM runs inside WSL (~/vllm-qual/.venv). Nothing is pushed or uploaded.
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path

Q = Path(__file__).resolve().parent
ROOT = Q.parents[1]
R = ROOT / "results" / "qualification"
PY = sys.executable
TRLPY = str(ROOT.parent / "competitors" / ".venv-trl" / "Scripts" / "python.exe")
WSL_ROOT = "/mnt/c" + str(ROOT).replace("\\", "/")[2:]


def sh(*argv):
    print("+", " ".join(map(str, argv)), flush=True)
    rc = subprocess.run([str(a) for a in argv], cwd=ROOT).returncode
    if rc != 0:  # never silently skip a failed experiment
        print(f"!! FAILED rc={rc}: {' '.join(map(str, argv))}", flush=True)
        with open(R / "failures.log", "a") as f:
            f.write(json.dumps({"argv": list(map(str, argv)), "rc": rc}) + "\n")
    return rc


COMPONENTS = {
    "math": lambda: sh(TRLPY, Q / "math_qual.py"),
    "security": lambda: sh(PY, Q / "security_qual.py"),
    "sealed": lambda: sh(PY, Q / "validate_sealed.py"),
    "dataset": lambda: sh(PY, Q / "dataset_integrity.py"),
    "cache_adv": lambda: sh(PY, Q / "cache_adversarial.py"),
    "cache": lambda: sh(PY, Q / "cache_bench.py", 100),
    "kv": lambda: sh(PY, Q / "kv_qual.py", "sweep"),
    "attention": lambda: [sh(PY, Q / "attention_qual.py", *a) for a in (
        ("profile", "8,256,64", "dense"), ("profile", "8,256,64", "tree"), ("profile", "8,1024,16", "dense"),
        ("profile", "8,1024,16", "tree"), ("memory", "8,256,64", "dense", "256"), ("memory", "8,256,256", "dense", "0"),
        ("memory", "8,256,256", "dense", "256"), ("memory", "8,256,256", "tree", "256"))],
    "sched": lambda: sh(PY, Q / "sched_qual.py"),
    "vllm": lambda: sh("wsl", "-d", "Ubuntu", "--", "bash", "-lc",
                       f"~/vllm-qual/.venv/bin/python {WSL_ROOT}/scripts/qualification/vllm_qual.py {WSL_ROOT}/results/qualification/vllm_qual.json float32"),
    "eval": lambda: [sh(PY, Q / "eval_tasks.py", "--split", s, "--k", "1", "--tag", "base") for s in ("sealed", "dev")],
    "e2e": lambda: [sh(PY, Q / "grpo_freetext.py", "--system", "repaired", "--steps", 4, "--out", R / "e2e" / "repaired_s0"),
                    sh(TRLPY, Q / "trl_grpo_freetext.py", "--steps", 4, "--out", R / "e2e" / "trl_matched_s0"),
                    sh(PY, Q / "grpo_freetext.py", "--system", "independent", "--steps", 4, "--out", R / "e2e" / "independent_s0"),
                    sh(PY, Q / "grpo_freetext.py", "--system", "frozen_ctrl", "--steps", 4, "--out", R / "e2e" / "frozen_ctrl_s0")],
    "verl": lambda: sh(PY, Q / "verl_math.py"),
}


def extended(seeds=(0, 1, 2), steps=200):
    """Predeclared extended-learning plan (not tuned on sealed outcomes). Conditions per seed:
    cheapRL GRPO, cheapRL GRPO + dynamic sampling, TRL GRPO matched. Dev eval every run end; sealed scored once."""
    for s in seeds:
        for name, extra in (("grpo", []), ("grpo_dyn", ["--dynamic_sampling"])):
            out = R / "extended" / f"{name}_s{s}"
            sh(PY, Q / "grpo_freetext.py", "--system", "repaired", "--steps", steps, "--seed", s,
               "--prompts_per_step", 2, *extra, "--out", out)
        sh(TRLPY, Q / "trl_grpo_freetext.py", "--steps", steps, "--seed", s, "--out", R / "extended" / f"trl_s{s}")


def report():
    lines = ["# Regenerated tables (from raw results)\n"]
    kv = R / "kv_rows.jsonl"
    if kv.exists():
        rows = [json.loads(l) for l in open(kv) if "failed_rc" not in l]
        ref = {(r["N"], r["P"], r["S"]): r["tokens"] for r in rows if r["method"] == "reference"}
        lines.append("## KV cache\n\n| N | P | S | method | warm total s | decode tok/s | cache MB | ideal MB | dup MB | peak WS MB | == reference |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for r in sorted(rows, key=lambda r: (r["P"], r["S"], r["N"], r["method"])):
            k = (r["N"], r["P"], r["S"])
            eq = "–" if k not in ref or r["method"] == "reference" else str(r["tokens"] == ref[k])
            cb = r.get("cache_physical_bytes")
            lines.append(f"| {r['N']} | {r['P']} | {r['S']} | {r['method']} | {r['warm_median']['total_s']:.2f} | "
                         f"{(r.get('rollout_tok_per_s') or 0):.1f} | {cb / 2**20 if cb else float('nan'):.1f} | "
                         f"{r['ideal_shared_bytes'] / 2**20:.1f} | {r['duplicated_bytes'] / 2**20:.1f} | "
                         f"{r['mem_end']['peak_wset_mb']:.0f} | {eq} |")
    (R / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", R / "tables.md")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    R.mkdir(parents=True, exist_ok=True)
    if mode == "smoke":
        for c in ("math", "security", "sealed"):
            COMPONENTS[c]()
        sh(PY, Q / "cache_bench.py", 2)
    elif mode == "quick":
        for c in ("math", "security", "sealed", "dataset", "cache_adv", "verl"):
            COMPONENTS[c]()
        sh(PY, Q / "kv_qual.py", "one", "8,512,32", "cheaprl_segkv")
        sh(PY, Q / "attention_qual.py", "profile", "8,256,64", "dense")
    elif mode == "full":
        for c in COMPONENTS:
            COMPONENTS[c]()
        report()
    elif mode == "component":
        COMPONENTS[sys.argv[2]]()
    elif mode in ("extended-learning", "resume"):
        seeds = (0, 1, 2)
        steps = 200
        if "--seeds" in sys.argv:
            seeds = tuple(int(x) for x in sys.argv[sys.argv.index("--seeds") + 1].split(","))
        if "--steps" in sys.argv:
            steps = int(sys.argv[sys.argv.index("--steps") + 1])
        extended(seeds, steps)
    elif mode == "report":
        report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
