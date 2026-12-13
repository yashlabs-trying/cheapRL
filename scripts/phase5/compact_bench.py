"""Length-aware batching ablation (A4): finished-row compaction on/off in cheaprl.inference.rollout.sample_groups.
Same prompts as rollout_bench.py (train-task chat prompts), EOS stopping, T=1.0, interleaved repeats.
Greedy exactness (compact on == off, token-identical) is checked first.  Raw: results/phase5/compact_bench.json"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "qualification"))
from cheaprl.inference.model import LocalModel  # noqa: E402
from cheaprl.inference.rollout import sample_groups  # noqa: E402
import train_tasks  # noqa: E402
from eval_tasks import REV, SYSTEM  # noqa: E402


def main():
    torch.set_num_threads(int(os.environ.get("QUAL_THREADS", "4")))
    m = LocalModel(revision=REV)
    tasks = train_tasks.build("train")
    P = [m.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["prompt"]}]) for t in tasks[:8]]
    R = {"greedy": {}, "timing": {}}
    a = sample_groups(m, P[:4], 2, temperature=0.0, max_new=96, seed=0, compact=0)
    b = sample_groups(m, P[:4], 2, temperature=0.0, max_new=96, seed=0, compact=0.25)
    R["greedy"] = {"token_identical": a.tokens == b.tokens, "compactions": b.stats["compactions"],
                   "slots_off": a.stats["decode_slots"], "slots_on": b.stats["decode_slots"]}
    print("greedy", R["greedy"], flush=True)
    for (n, G, S) in [(4, 4, 128), (8, 4, 128)]:
        rows = {"off": [], "on": []}
        for rep in range(3):
            for name, c in (("off", 0), ("on", 0.25)):
                r = sample_groups(m, P[:n], G, temperature=1.0, max_new=S, seed=100 + rep, compact=c)
                rows[name].append({"seconds": r.seconds, "generated": r.generated_tokens, "tok_per_s": r.generated_tokens / r.seconds,
                                   "decode_slots": r.stats["decode_slots"], "wasted": r.stats["wasted_decode_slots"],
                                   "compactions": r.stats["compactions"]})
        med = {k: sorted(x["tok_per_s"] for x in v)[1] for k, v in rows.items()}
        R["timing"][f"n{n}_G{G}_S{S}_eos"] = {"runs": rows, "median_tok_per_s": med, "speedup": med["on"] / med["off"]}
        print(n, G, S, med, round(med["on"] / med["off"], 3), flush=True)
    (ROOT / "results" / "phase5" / "compact_bench.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
