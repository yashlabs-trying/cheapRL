"""Run veRL's upstream GRPO advantage function (extracted verbatim by AST from the bb7ae42 clone, no veRL runtime
dependencies needed) against cheapRL's group_advantages on the same reward groups."""
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cheaprl.training.grpo_hf import group_advantages  # noqa: E402

SRC = ROOT.parent / "competitors" / "verl" / "verl" / "trainer" / "ppo" / "core_algos.py"
tree = ast.parse(SRC.read_text(encoding="utf-8"))
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_grpo_outcome_advantage")
fn.decorator_list = []
ns = {"torch": torch, "np": np, "defaultdict": defaultdict, "Optional": __import__("typing").Optional, "AlgoConfig": object}
exec(compile(ast.Module([fn], []), str(SRC), "exec"), ns)
verl_adv = ns["compute_grpo_outcome_advantage"]

groups = [[1, 0, 0, 1], [1, 0, 0, 0, 0, 0, 0, 0], [0.5, 0.2, 0.9, 0.1, 0.7, 0.3], [1, 1, 1, 1], [1e6, -1e6, 3, 0], [0, 0, 0, 1]]
rows = []
for g in groups:
    scores = torch.tensor(g, dtype=torch.float64)
    mask = torch.ones(len(g), 3, dtype=torch.float64)
    scores_tok = torch.zeros(len(g), 3, dtype=torch.float64); scores_tok[:, -1] = scores
    a, _ = verl_adv(token_level_rewards=scores_tok, response_mask=mask, index=np.array(["p"] * len(g)))
    va = a[:, 0].tolist()
    ca = group_advantages(g)
    ratio = (np.array(va) / np.array(ca)).tolist() if ca else None
    rows.append({"rewards": g, "verl": va, "cheaprl": ca, "verl_over_cheaprl": ratio,
                 "expected_bessel_ratio": ((len(g) - 1) / len(g)) ** 0.5})
    print(g, "verl/cheaprl:", None if ratio is None else round(ratio[0], 6), "expected", round(((len(g) - 1) / len(g)) ** 0.5, 6),
          "| zero-var verl adv:", va if ca is None else "")
(ROOT / "results" / "qualification" / "verl_math.json").write_text(json.dumps(rows, indent=1))
