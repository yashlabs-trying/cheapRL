"""Architecture metrics for cheaprl/: lines (non-blank, total), files, modules, deps, import latency, idle memory,
public options, duplicate GRPO implementations. Usage: python scripts/phase5/arch_metrics.py LABEL"""
from __future__ import annotations
import ast, json, os, subprocess, sys, time, tomllib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

def main(label):
    pkg = ROOT / "cheaprl"
    files = sorted(pkg.rglob("*.py"))
    total = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in files)
    nonblank = sum(1 for p in files for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
    per = {str(p.relative_to(ROOT)).replace("\\", "/"): len(p.read_text(encoding="utf-8").splitlines()) for p in files}
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    # public config options = fields of public config dataclasses + keyword args of public training/inference entry points
    opts = 0
    grpo_impls = []
    for p in files:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and "grpo" in n.name.lower() and "loss" in n.name.lower():
                grpo_impls.append(f"{p.name}:{n.name}")
            if isinstance(n, ast.ClassDef) and n.name.endswith("Config"):
                opts += sum(isinstance(b, ast.AnnAssign) for b in n.body)
    mod = "cheaprl.training.grpo_hf" if (pkg / "training" / "grpo_hf.py").exists() else "cheaprl.training.trainer"
    code = ("import time,os;t=time.perf_counter();import " + mod + ", cheaprl.artifacts;"
            "print(time.perf_counter()-t)")
    lat = []
    for _ in range(5):
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        lat.append(float(r.stdout.strip()))
    lat.sort()
    out = {"label": label, "lines_total": total, "lines_nonblank": nonblank, "files": len(files),
           "modules": len([p for p in files if p.name != "__init__.py"]),
           "mandatory_deps": proj["dependencies"], "optional_deps": proj.get("optional-dependencies", {}),
           "import_latency_s_median": lat[2], "config_options": opts, "grpo_loss_impls": grpo_impls, "per_file": per}
    dst = ROOT / "results" / "phase5" / f"arch_{label}.json"
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_file"}, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])
