"""Aggregate a train.py log: budgets in every accounting (updates, generated tokens, useful groups, CPU-free wall)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for spec in sys.argv[1:]:
    tag, _, rng = spec.partition(":")
    L = [json.loads(l) for l in (ROOT / "results/phase6/train" / tag / "log.jsonl").open()]
    if rng:
        a, b = map(int, rng.split("-")); L = [r for r in L if a <= r["step"] <= b]
    s = lambda k: sum((r.get(k) or 0) for r in L)
    groups_drawn = sum(r["groups"] * r["draws"] for r in L)
    out = {"run": spec, "steps": len(L), "updates": sum(1 for r in L if r["useful_groups"]),
           "useful_groups": s("useful_groups"), "group_draws_upper_bound": groups_drawn,
           "completions": s("samples"), "successes": round(sum(r["reward_mean"] * r["samples"] for r in L)),
           "generated_tokens": s("generated_tokens"), "trained_tokens": s("trained_tokens"),
           "wall_h": round(s("step_s") / 3600, 3), "rollout_h": round(s("rollout_s") / 3600, 3),
           "useful_groups_per_hour": round(s("useful_groups") / (s("step_s") / 3600), 2),
           "useful_groups_per_10k_tokens": round(1e4 * s("useful_groups") / max(1, s("generated_tokens")), 3),
           "mean_draws": round(s("draws") / len(L), 2), "peak_rss_mb": max(r["rss_mb"] for r in L),
           "min_avail_mb": min(r["avail_mb"] for r in L),
           "max_kl": max((r["kl_to_base"] or 0) for r in L), "max_grad_norm": round(max(r["grad_norm"] for r in L), 3),
           "entropy_first5_last5": [round(sum(r["entropy"] for r in L[:5]) / 5, 3), round(sum(r["entropy"] for r in L[-5:]) / 5, 3)],
           "eos_rate": round(s("eos_rate") / len(L), 3)}
    print(json.dumps(out))
