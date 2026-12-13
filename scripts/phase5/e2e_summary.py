"""Summarise repeated end-to-end runs: median, min, max, IQR per system and per stage, plus tokens and tok/s.
Raw: results/phase5/e2e_summary.json"""
from __future__ import annotations
import glob, json, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "results" / "phase5" / "e2e"


def stats(xs):
    xs = sorted(xs)
    if not xs:
        return None
    q = statistics.quantiles(xs, n=4) if len(xs) >= 2 else [xs[0]] * 3
    return {"median": statistics.median(xs), "min": xs[0], "max": xs[-1], "iqr": q[2] - q[0], "n": len(xs),
            "cv": (statistics.pstdev(xs) / statistics.mean(xs)) if len(xs) > 1 and statistics.mean(xs) else 0.0}


def phase5_run(d):
    rows = [json.loads(l) for l in open(d / "steps.jsonl")]
    s = json.loads((d / "run_summary.json").read_text())
    return {"train_wall_s": s["train_wall_s"], "load_s": s["load_s"],
            "rollout_s": sum(r["rollout_s"] for r in rows), "reward_s": sum(r["verify_s"] for r in rows),
            "ref_kl_s": sum(r["ref_s"] for r in rows), "update_s": sum(r["loss_s"] for r in rows),
            "generated_tokens": sum(r["generated_tokens"] for r in rows), "updates": sum(r["useful_groups"] > 0 for r in rows),
            "trained_tokens": sum(r["trained_tokens"] for r in rows),
            "useful_groups": sum(r["useful_groups"] for r in rows), "draws": sum(r.get("draws", 1) for r in rows),
            "rewards": [r["reward_mean"] for r in rows]}


def phase4_run(d):
    rows = [json.loads(l) for l in open(d / "steps.jsonl")]
    s = json.loads((d / "run_summary.json").read_text())
    t = lambda k: sum(r["timings_s"][k] for r in rows)
    G = s["cfg"]["G"]
    return {"train_wall_s": s["train_wall_s"], "load_s": s["load_s"], "rollout_s": t("rollout"), "reward_s": t("reward"),
            "ref_kl_s": 0.0, "update_s": t("loss_fwd") + t("backward") + t("optimizer") + t("advantage"),
            "generated_tokens": sum(r["mean_len"] * G * r["groups_drawn"] for r in rows),
            "updates": sum(r["updated"] for r in rows), "rewards": [r["reward_mean"] for r in rows],
            "trained_tokens": sum(r["mean_len"] * G * r["mixed_groups"] for r in rows if r["updated"])}


def trl_run(d):
    s = json.loads((d / "trl_summary.json").read_text())
    st = s["stage_s"]
    ntok = s["log_history"][-2]["num_tokens"] if len(s["log_history"]) > 1 else None
    return {"train_wall_s": s["train_wall_s"], "load_s": s["load_s"], "rollout_s": st["generate"], "reward_s": st["reward"],
            "ref_kl_s": 0.0, "update_s": st["training_step"] - st["generate_and_score"],
            "generated_tokens": None, "trained_tokens": None, "updates": s["steps"], "rewards": [sum(r) / len(r) for r in s["rewards"]]}


def main():
    out = {}
    systems = {"phase5": phase5_run, "phase5_b4": phase5_run, "phase5_b4_dyn": phase5_run, "phase4_repaired": phase4_run, "phase4_repaired_b4": phase4_run, "trl_matched": trl_run}
    for sys_, fn in systems.items():
        runs = []
        for d in sorted(glob.glob(str(E / f"{sys_}_r[0-9]*"))):
            try:
                runs.append(fn(Path(d)))
            except FileNotFoundError:
                pass
        if not runs:
            continue
        keys = [k for k in runs[0] if k not in ("rewards",) and runs[0][k] is not None]
        out[sys_] = {"runs": runs, **{k: stats([r[k] for r in runs]) for k in keys}}
        if runs[0]["generated_tokens"]:
            out[sys_]["rollout_tok_per_s"] = stats([r["generated_tokens"] / r["rollout_s"] for r in runs])
        if runs[0].get("trained_tokens"):
            out[sys_]["update_s_per_1k_trained_tokens"] = stats([1000 * r["update_s"] / r["trained_tokens"] for r in runs])
        out[sys_]["identical_rewards_across_repeats"] = all(r["rewards"] == runs[0]["rewards"] for r in runs)
    (ROOT / "results" / "phase5" / "e2e_summary.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, {m: round(v[m]["median"], 2) for m in ("train_wall_s", "rollout_s", "reward_s", "ref_kl_s", "update_s") if v.get(m)},
              "cv_wall", round(v["train_wall_s"]["cv"], 3), "n", v["train_wall_s"]["n"],
              "tok/s", v.get("rollout_tok_per_s", {}).get("median"), "upd s/1k tok", (v.get("update_s_per_1k_trained_tokens") or {}).get("median"),
              "gen", v["generated_tokens"]["median"] if v.get("generated_tokens") else None)


if __name__ == "__main__":
    main()
