"""Dataset validation for the Phase 6 benchmark (writes results/phase6/tasks/validation.json).

Checks: split sizes / category / level balance; template disjointness across splits; exact duplicates; near-duplicate
similarity of every held-out task to its nearest training task (char 5-gram Jaccard over objective+observation);
determinism (regenerating a task gives the same digest and observation); reference stability (references pass again
on a fresh build); negative controls already enforced at admission (re-counted here); prompt length budget.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench import OUT, generate, load  # noqa: E402
from env import Env, admission  # noqa: E402


def grams(s, n=5):
    s = " ".join(s.split())
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def main(sample_runs=48):
    splits = {s: load(s) for s in ("train", "dev", "diag", "blind")}
    rep = {"sizes": {s: len(v) for s, v in splits.items()},
           "by_category": {s: dict(sorted(Counter(t.category for t in v).items())) for s, v in splits.items()},
           "by_level": {s: dict(sorted(Counter(t.level for t in v).items())) for s, v in splits.items()}}
    tmpl = {s: {t.template for t in v} for s, v in splits.items()}
    rep["template_overlap"] = {f"{a}&{b}": sorted(tmpl[a] & tmpl[b]) for a in tmpl for b in tmpl if a < b}
    keys = Counter(hashlib.sha256(json.dumps([t.objective, t.files, t.setup], sort_keys=True).encode()).hexdigest()
                   for v in splits.values() for t in v)
    rep["exact_duplicates"] = sum(c - 1 for c in keys.values() if c > 1)
    train_g = [(t.id, grams(t.objective + "\n" + t.observation)) for t in splits["train"]]
    near = {}
    for s in ("dev", "diag", "blind"):
        sims = []
        for t in splits[s]:
            g = grams(t.objective + "\n" + t.observation)
            best = max(((jacc(g, tg), tid) for tid, tg in train_g), default=(0, None))
            sims.append((round(best[0], 3), t.id, best[1]))
        sims.sort(reverse=True)
        near[s] = {"max": sims[0][0], "mean": round(sum(x[0] for x in sims) / len(sims), 3), "top3": sims[:3]}
    # within-train similarity, for scale: nearest other instance of the same template
    within = []
    for i, (tid, g) in enumerate(train_g[:60]):
        within.append(max(jacc(g, g2) for j, (t2, g2) in enumerate(train_g) if j != i and t2.split("-")[1] == tid.split("-")[1]))
    near["train_same_template_reference"] = {"mean": round(sum(within) / len(within), 3)}
    rep["near_duplicates_vs_train"] = near
    adm = json.loads((OUT / "admission.json").read_text())
    rep["admission"] = {"tasks": len(adm), "admitted": sum(a["admitted"] for a in adm.values()),
                        "controls_passed_wrongly": sum(len(a["controls_passed_wrongly"]) for a in adm.values())}
    # determinism: regenerate everything from seeds, compare digests
    regen = {t.id: t for t in generate()}
    mism = [t.id for v in splits.values() for t in v if regen[t.id].digest() != t.digest()]
    rep["regeneration_digest_mismatches"] = mism
    # fresh build of a sample: same observation, reference passes again
    rng = random.Random(6)
    sample = [regen[t.id] for t in rng.sample([t for v in splits.values() for t in v], sample_runs)]
    by_id = {t.id: t for v in splits.values() for t in v}
    env = Env()
    env.build(sample)
    obs_diff = [t.id for t in sample if t.observation != by_id[t.id].observation]
    again = admission(env, sample)
    rep["rebuild_sample"] = {"n": len(sample), "observation_mismatches": obs_diff,
                             "admitted_again": sum(a["admitted"] for a in again.values())}
    # the frozen state replays: reference on the STORED state passes
    stored = [by_id[t.id] for t in sample]
    res = env.run_scripts(stored, [t.reference for t in stored])
    rep["stored_state_reference_pass"] = sum(r["reward"] for r in res)
    lens = sorted(len(t.prompt) for v in splits.values() for t in v)
    rep["prompt_chars"] = {"min": lens[0], "median": lens[len(lens) // 2], "max": lens[-1]}
    rep["truncated_observations"] = sum("[... truncated ...]" in t.observation for v in splits.values() for t in v)
    (OUT / "validation.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
