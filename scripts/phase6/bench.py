"""Build, validate and freeze the Phase 6 benchmark.

Splits are by TEMPLATE (problem structure): train 300 (5 templates x 10 per category), dev 30 (1 x 5), diag 60
(2 x 5), blind 60 (2 x 5). Every task must pass admission (reference passes; empty / fabricated-success /
copied-prompt / destructive scripts fail) before it is written.

  python scripts/phase6/bench.py build [CATS]     -> results/phase6/tasks/<split>.jsonl (+ admission.json)
  python scripts/phase6/bench.py manifest         -> results/phase6/tasks/manifest.json (sha256 per split)
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from env import Env, Task, admission, verify_program  # noqa: E402
from tasks_common import Reject  # noqa: E402

OUT = HERE.parents[1] / "results" / "phase6" / "tasks"
PER_TEMPLATE = {"train": 10, "dev": 5, "diag": 5, "blind": 5}


def registry():
    import tasks_python
    mods = {"A": tasks_python}
    for cat, name in (("B", "tasks_git"), ("C", "tasks_sql"), ("D", "tasks_config"), ("E", "tasks_deps"), ("F", "tasks_workflow")):
        try:
            mods[cat] = __import__(name)
        except ModuleNotFoundError:
            pass
    return {cat: m.TEMPLATES for cat, m in mods.items()}


def generate(cats=None) -> list[Task]:
    tasks = []
    for cat, templates in registry().items():
        if cats and cat not in cats:
            continue
        for tid, level, split, fn in templates:
            seen, k, attempt = set(), 0, 0
            while k < PER_TEMPLATE[split]:
                attempt += 1
                assert attempt < 200, f"{tid}: cannot generate enough distinct instances"
                rng = random.Random(f"{tid}:{attempt}")
                try:
                    d = fn(rng)
                except Reject:
                    continue
                key = hashlib.sha256(json.dumps([d["objective"], d["files"], d.get("setup", "")], sort_keys=True).encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                compile(verify_program(Task(id="x", split=split, category=cat, level=level, template=tid,
                                            objective="", files={}, setup="", observe="", verify=d["verify"],
                                            reference=""), "TOKEN"), f"<verify {tid}>", "exec")
                tasks.append(Task(id=f"{split}-{tid}-{k:02d}", split=split, category=cat, level=level, template=tid,
                                  objective=d["objective"], files=d["files"], setup=d.get("setup", ""),
                                  observe=d.get("observe", "ls -la"), verify=d["verify"], reference=d["reference"],
                                  extra={"seed": f"{tid}:{attempt}"}))
                k += 1
    return tasks


def build(cats=None, batch=24):
    env = Env()
    tasks = generate(cats)
    adm = {}
    for i in range(0, len(tasks), batch):
        part = tasks[i:i + batch]
        env.build(part)
        adm.update(admission(env, part))
        print(f"built {i + len(part)}/{len(tasks)}; rejected so far: {sum(not a['admitted'] for a in adm.values())}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rejected = {k: v for k, v in adm.items() if not v["admitted"]}
    old = json.loads((OUT / "admission.json").read_text()) if (OUT / "admission.json").exists() else {}
    old.update(adm)
    (OUT / "admission.json").write_text(json.dumps(old, indent=1))
    by_split = {}
    for t in tasks:
        if adm[t.id]["admitted"]:
            by_split.setdefault(t.split, []).append(t)
    for split, ts in by_split.items():
        path = OUT / f"{split}.jsonl"
        keep = [json.loads(l) for l in path.open()] if path.exists() else []
        keep = [r for r in keep if r["category"] not in {t.category for t in ts}]
        with path.open("w") as f:
            for r in keep + [asdict(t) for t in ts]:
                f.write(json.dumps(r) + "\n")
    print(json.dumps({"rejected": rejected}, indent=1)[:4000])
    return tasks, adm


def load(split: str) -> list[Task]:
    return [Task(**json.loads(l)) for l in (OUT / f"{split}.jsonl").open()]


def manifest():
    m = {}
    for split in ("train", "dev", "diag", "blind"):
        p = OUT / f"{split}.jsonl"
        if p.exists():
            ts = load(split)
            m[split] = {"n": len(ts), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "task_digests": {t.id: t.digest() for t in ts},
                        "by_category": {c: sum(t.category == c for t in ts) for c in "ABCDEF"},
                        "by_level": {l: sum(t.level == l for t in ts) for l in (1, 2, 3)},
                        "templates": sorted({t.template for t in ts})}
    (OUT / "manifest.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("n", "sha256", "by_category", "by_level")} for k, v in m.items()}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None)
    elif cmd == "manifest":
        manifest()
