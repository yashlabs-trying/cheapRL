"""PHASE 5 mathematical regression (copy of the Phase 4 math_qual.py adapted to the canonical cheaprl.training.grpo).
C = independent path, D = packed path, E = packed path with chunked (checkpointed) LM head + log-softmax
(chunks of 2 rows, forced). The CPU tree path no longer exists. Extra: zero_variance_semantics().

Original header: Mathematical correctness qualification (Phase 4, section 7).

Compares, on identical inputs, the per-token GRPO objective computed by
  A  an independent PyTorch reference written here (no cheapRL code),
  B  TRL's own GRPOTrainer._compute_loss (pinned commit, isolated venv),
  C  cheapRL independent path,  D  cheapRL dense packed path,  E  cheapRL tree packed path.

Objective aligned across all five (TRL loss_type="dapo"):
  loss = sum_{i,t} mask_it * ( -min(r_it A_i, clip(r_it, 1-eps, 1+eps) A_i) + beta * k3_it ) / N_tokens
  r_it = exp(logp_new - logp_old),  logp at temperature T,  k3 = exp(ref-lp) - (ref-lp) - 1
Advantages are supplied identically to every implementation; the two advantage
*definitions* (cheapRL: population std; TRL: Bessel-corrected std) are compared separately.

Run with the TRL venv:  competitors/.venv-trl/Scripts/python.exe scripts/qualification/math_qual.py
Tiny Qwen2 model in fp64 with an fp64 RMSNorm (HF upcasts RMSNorm to fp32).
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "phase5"
OUT.mkdir(parents=True, exist_ok=True)

from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM  # noqa: E402
from transformers.models.qwen2 import modeling_qwen2  # noqa: E402

from cheaprl.training.grpo import (GroupData, group_advantages, independent_grpo_loss, pack_shared,  # noqa: E402
                                   packed_grpo_loss, packed_logprobs)
CHUNK = None  # set in main(): bytes for 2 rows of the tiny model's vocabulary

TOL = {  # predeclared, fp64: reductions over <1e3 terms in different orders
    "loss_rel": 1e-10, "grad_rel": 1e-9, "grad_cos_min": 1 - 1e-12,
    "post_update_logit_abs": 1e-8, "param_abs": 1e-10,
}
# TRL returns per-token log-probs in float32 by design (_get_per_token_logps_and_entropies -> fp32 even for an
# fp64 model; measured 5.9e-7 abs vs fp64 reference). It is judged at fp32 tolerances, declared here before use.
TOL_TRL = {"loss_rel": 1e-5, "loss_abs": 1e-6, "grad_rel": 1e-5, "param_abs": 1e-4, "post_update_logit_abs": 1e-4}
MODEL_DIR = None


def _fp64_rmsnorm(self, x):
    var = x.pow(2).mean(-1, keepdim=True)
    return self.weight * (x * torch.rsqrt(var + self.variance_epsilon))


modeling_qwen2.Qwen2RMSNorm.forward = _fp64_rmsnorm


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      tie_word_embeddings=False, attn_implementation="sdpa")
    m = Qwen2ForCausalLM(cfg).double()
    with torch.no_grad():  # larger lm_head so logprobs are not all ~ -log(V)
        m.lm_head.weight.mul_(30.0)
    return m.train()


# ---------------------------------------------------------------- A: independent reference
def ref_logprobs(model, prompt, resp, T):
    ids = torch.tensor([list(prompt) + list(resp)])
    logits = model(input_ids=ids).logits[0, len(prompt) - 1:len(prompt) - 1 + len(resp)] / T
    lsm = torch.log_softmax(logits, -1)
    lp = lsm.gather(-1, torch.tensor(resp).unsqueeze(-1)).squeeze(-1)
    ent = -(lsm.exp() * lsm).sum(-1)
    return lp, ent


def ref_loss(model, groups, T, eps, beta, n_tokens):
    total, ents = 0.0, []
    for g in groups:
        for i, resp in enumerate(g["responses"]):
            lp, ent = ref_logprobs(model, g["prompt"], resp, T)
            m = torch.tensor(g["masks"][i], dtype=lp.dtype)
            r = torch.exp(lp - g["old"][i])
            a = g["adv"][i]
            pt = -torch.minimum(r * a, torch.clamp(r, 1 - eps, 1 + eps) * a)
            if beta:
                d = g["ref"][i] - lp
                pt = pt + beta * (torch.exp(d) - d - 1)
            total = total + (pt * m).sum() / n_tokens
            ents.append((ent.detach() * m).sum())
    return total, float(sum(ents) / n_tokens)


# ---------------------------------------------------------------- B: TRL
_TRAINER = {}


def trl_trainer(model, T, beta, G, bias_kl=False):
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    if beta:  # TRL loads a reference model by name when beta > 0; give it a saved copy (ref logps are supplied)
        d = tempfile.mkdtemp(); model.save_pretrained(d); model.config._name_or_path = d
    args = GRPOConfig(output_dir=tempfile.mkdtemp(), use_cpu=True, per_device_train_batch_size=G,
                      num_generations=G, max_completion_length=16, beta=beta, epsilon=0.2, temperature=T,
                      loss_type="dapo", report_to="none", bf16=False, fp16=False, logging_steps=1,
                      gradient_accumulation_steps=1, num_iterations=1,
                      use_bias_correction_kl=bias_kl)  # matched objective: classic k3; TRL default is True
    ds = Dataset.from_dict({"prompt": ["x"] * G})
    tr = GRPOTrainer(model=model, reward_funcs=lambda completions, **kw: [0.0] * len(completions),
                     args=args, train_dataset=ds, processing_class=tok)
    tr.current_gradient_accumulation_steps = 1  # set by Trainer's loop; 1 == no accumulation (as configured)
    return tr


def trl_loss(trainer, groups, n_tokens, beta):
    B = sum(len(g["responses"]) for g in groups)
    Pm = max(len(g["prompt"]) for g in groups)
    Sm = max(len(r) for g in groups for r in g["responses"])
    pid = torch.zeros(B, Pm, dtype=torch.long); pm = torch.zeros(B, Pm, dtype=torch.long)
    cid = torch.zeros(B, Sm, dtype=torch.long); cm = torch.zeros(B, Sm, dtype=torch.long)
    adv = torch.zeros(B, dtype=torch.float64); old = torch.zeros(B, Sm, dtype=torch.float64)
    ref = torch.zeros(B, Sm, dtype=torch.float64)
    k = 0
    for g in groups:
        P = len(g["prompt"])
        for i, resp in enumerate(g["responses"]):
            pid[k, Pm - P:] = torch.tensor(g["prompt"]); pm[k, Pm - P:] = 1          # left padding (TRL)
            cid[k, :len(resp)] = torch.tensor(resp); cm[k, :len(resp)] = torch.tensor(g["masks"][i])
            old[k, :len(resp)] = g["old"][i]; adv[k] = g["adv"][i]
            if beta:
                ref[k, :len(resp)] = g["ref"][i]
            k += 1
    inputs = {"prompt_ids": pid, "prompt_mask": pm, "completion_ids": cid, "completion_mask": cm,
              "advantages": adv, "old_per_token_logps": old, "num_items_in_batch": torch.tensor(float(n_tokens))}
    if beta:
        inputs["ref_per_token_logps"] = ref
    trainer.model.train()
    return trainer._compute_loss(trainer.model, inputs)


# ---------------------------------------------------------------- C/D/E: cheapRL
def cheap_loss(model, groups, T, eps, beta, n_tokens, path):
    total = None
    for g in groups:
        gd = GroupData(tuple(g["prompt"]), [tuple(r) for r in g["responses"]], [tuple(m) for m in g["masks"]],
                       [o.clone() for o in g["old"]], list(g["adv"]),
                       ref_logprobs=[r.clone() for r in g["ref"]] if beta else None)
        if path == "independent":
            loss, _ = independent_grpo_loss(model, [gd], clip=eps, temperature=T, ntok_norm=n_tokens, kl_beta=beta)
        else:
            loss, _ = packed_grpo_loss(model, gd, clip=eps, temperature=T, ntok_norm=n_tokens, kl_beta=beta,
                                       chunk_bytes=CHUNK if path == "chunked" else None)
        total = loss if total is None else total + loss
    return total


# ---------------------------------------------------------------- cases
def make_case(name, seed, prompts, lens, rewards, *, T=1.0, beta=0.0, old_noise=0.0, eos_trunc=False):
    g = torch.Generator().manual_seed(seed)
    base = tiny_model(seed)
    groups = []
    for P, L, R in zip(prompts, lens, rewards):
        prompt = torch.randint(100, 5000, (P,), generator=g).tolist()
        resps = [torch.randint(100, 5000, (l,), generator=g).tolist() for l in L]
        masks = []
        for l in L:
            m = [1] * l
            if eos_trunc and l > 2:  # tokens after an EOS at position l-2 are excluded from the loss
                m[-1] = 0
            masks.append(m)
        with torch.no_grad():
            cur = [ref_logprobs(base, prompt, r, T)[0] for r in resps]
        old = [c + old_noise * torch.randn(c.shape, generator=g, dtype=c.dtype) for c in cur]
        refl = [c + 0.3 * torch.randn(c.shape, generator=g, dtype=c.dtype) for c in cur]
        adv = group_advantages(R) or [0.0] * len(R)
        groups.append({"prompt": prompt, "responses": resps, "masks": masks, "old": old, "ref": refl,
                       "adv": adv, "rewards": R})
    n_tokens = sum(sum(m) for gr in groups for m in gr["masks"])
    return {"name": name, "seed": seed, "groups": groups, "T": T, "beta": beta, "n_tokens": n_tokens}


CASES = [
    lambda: make_case("single_token_prompt", 1, [1], [[3, 5, 2, 4]], [[1, 0, 0, 1]]),
    lambda: make_case("variable_completion_lengths", 2, [6], [[1, 7, 3, 9, 2, 5]], [[1, 0, 1, 0, 0, 1]]),
    lambda: make_case("variable_prompt_lengths_2groups", 3, [3, 9], [[4, 2, 5, 3], [6, 1, 3, 4]],
                      [[1, 0, 0, 0], [0, 1, 1, 0]]),
    lambda: make_case("all_correct_plus_mixed", 4, [5, 5], [[3, 4, 2, 5], [4, 4, 3, 2]],
                      [[1, 1, 1, 1], [1, 0, 1, 0]]),
    lambda: make_case("all_incorrect_plus_mixed", 5, [5, 5], [[3, 4, 2, 5], [4, 4, 3, 2]],
                      [[0, 0, 0, 0], [0, 0, 1, 0]]),
    lambda: make_case("near_zero_variance", 6, [4], [[3, 3, 3, 3]], [[1.0, 1.0, 1.0, 1.0 + 1e-7]]),
    lambda: make_case("extreme_rewards", 7, [4], [[3, 5, 4, 2]], [[1e6, -1e6, 3.0, 0.0]]),
    lambda: make_case("temperature_0.7", 8, [5], [[4, 3, 5, 2]], [[1, 0, 0, 1]], T=0.7),
    lambda: make_case("temperature_1.3", 9, [5], [[4, 3, 5, 2]], [[1, 0, 0, 1]], T=1.3),
    lambda: make_case("active_clipping", 10, [5], [[4, 6, 3, 5]], [[1, 0, 0, 1]], old_noise=0.6),
    lambda: make_case("eos_truncation_mask", 11, [5], [[4, 6, 3, 5]], [[0, 1, 0, 1]], eos_trunc=True),
    lambda: make_case("nonzero_kl", 12, [5], [[4, 6, 3, 5]], [[1, 0, 1, 0]], beta=0.04, old_noise=0.3),
    lambda: make_case("ragged_large_group", 13, [7], [[1, 9, 2, 8, 3, 7, 4, 6]], [[1, 0, 0, 1, 1, 0, 0, 0]]),
]


def grads(model):
    return torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), dtype=p.dtype)
                      for p in model.parameters()])


def compare(gref, g):
    d = (g - gref)
    return {"grad_max_abs": float(d.abs().max()), "grad_rel_l2": float(d.norm() / gref.norm().clamp_min(1e-300)),
            "grad_cos": float(torch.dot(g, gref) / (g.norm() * gref.norm()).clamp_min(1e-300))}


def run_case(case_fn):
    case = case_fn()
    T, beta, N, groups = case["T"], case["beta"], case["n_tokens"], case["groups"]
    G = max(len(g["responses"]) for g in groups)
    out = {"case": case["name"], "n_tokens": N, "groups": len(groups),
           "advantages": [[round(a, 6) for a in g["adv"]] for g in groups]}
    impls = {}
    # A reference
    m = tiny_model(case["seed"]); loss, ent = ref_loss(m, groups, T, 0.2, beta, N); loss.backward()
    impls["A_reference"] = (float(loss), grads(m)); out["entropy_ref"] = ent
    # B TRL
    m = tiny_model(case["seed"])
    try:
        tr = trl_trainer(m, T, beta, G)
        loss = trl_loss(tr, groups, N, beta); loss.backward()
        impls["B_trl"] = (float(loss), grads(tr.model))
        mt = tr._metrics.get("train", {})
        out["trl_entropy"] = float(mt["entropy"][-1]) if mt.get("entropy") else None
    except Exception as e:  # recorded, never silently skipped
        out["B_trl_error"] = f"{type(e).__name__}: {e}"[:400]
    if beta:  # TRL default (bias-corrected KL): a different algorithm, reported, not judged
        m = tiny_model(case["seed"])
        tr = trl_trainer(m, T, beta, G, bias_kl=True)
        loss = trl_loss(tr, groups, N, beta); loss.backward()
        lref, gref = impls["A_reference"]
        out["trl_default_bias_corrected_kl"] = {"loss_abs_diff": abs(float(loss) - lref),
                                                 **compare(gref, grads(tr.model))}
    for path, key in (("independent", "C_cheaprl_independent"), ("packed", "D_cheaprl_packed"),
                      ("chunked", "E_cheaprl_packed_chunked")):
        m = tiny_model(case["seed"]); loss = cheap_loss(m, groups, T, 0.2, beta, N, path); loss.backward()
        impls[key] = (float(loss), grads(m))
    lref, gref = impls["A_reference"]
    out["results"] = {}
    for k, (l, g) in impls.items():
        r = {"loss": l, "loss_abs_diff": abs(l - lref), "loss_rel_diff": abs(l - lref) / max(abs(lref), 1e-300),
             **compare(gref, g)}
        t = TOL_TRL if k == "B_trl" else TOL
        r["pass"] = (r["loss_rel_diff"] <= t["loss_rel"] or r["loss_abs_diff"] <= t.get("loss_abs", 1e-14)) and \
                    (r["grad_rel_l2"] <= t["grad_rel"] or float(gref.norm()) == 0.0)
        out["results"][k] = r
    return out


def optimizer_trajectory(steps=3, lr=1e-3):
    """Multiple Adam updates with fixed old logprobs: ratios move off 1 and clipping engages."""
    case = make_case("adam_3_steps", 20, [6], [[4, 7, 3, 5, 6, 2]], [[1, 0, 0, 1, 0, 1]], old_noise=0.0)
    T, N, groups = case["T"], case["n_tokens"], case["groups"]
    probe = torch.tensor([groups[0]["prompt"] + groups[0]["responses"][1]])
    finals = {}
    for key in ("A_reference", "B_trl", "C_cheaprl_independent", "D_cheaprl_packed", "E_cheaprl_packed_chunked"):
        m = tiny_model(case["seed"])
        tr = trl_trainer(m, T, 0.0, 6) if key == "B_trl" else None
        model = tr.model if tr else m
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            if key == "A_reference":
                loss = ref_loss(model, groups, T, 0.2, 0.0, N)[0]
            elif key == "B_trl":
                loss = trl_loss(tr, groups, N, 0.0)
            else:
                loss = cheap_loss(model, groups, T, 0.2, 0.0, N, key.split("_")[-1])
            loss.backward(); opt.step()
        with torch.no_grad():
            finals[key] = (torch.cat([p.detach().flatten() for p in model.parameters()]),
                           model(input_ids=probe).logits[0].clone())
    pref, lref = finals["A_reference"]
    res = {}
    for k, (p, l) in finals.items():
        res[k] = {"param_max_abs_diff": float((p - pref).abs().max()),
                  "post_update_logit_max_abs_diff": float((l - lref).abs().max()),
                  "greedy_agree": float((l.argmax(-1) == lref.argmax(-1)).double().mean())}
        t = TOL_TRL if k == "B_trl" else TOL
        res[k]["pass"] = res[k]["param_max_abs_diff"] <= t["param_abs"] and \
            res[k]["post_update_logit_max_abs_diff"] <= t["post_update_logit_abs"]
    return res


def grad_accumulation():
    """cheapRL accumulates per-group backward() with a global token normaliser; must equal one batch."""
    case = make_case("accumulation", 30, [4, 8], [[3, 5, 2, 4], [6, 2, 3, 1]], [[1, 0, 0, 1], [0, 1, 1, 0]])
    N, groups = case["n_tokens"], case["groups"]
    m1 = tiny_model(30); ref_loss(m1, groups, 1.0, 0.2, 0.0, N)[0].backward(); g1 = grads(m1)
    m2 = tiny_model(30)
    for g in groups:  # two micro-batches, separate backward calls
        cheap_loss(m2, [g], 1.0, 0.2, 0.0, N, "chunked").backward()
    r = compare(g1, grads(m2)); r["pass"] = r["grad_rel_l2"] <= TOL["grad_rel"]
    return r


def sibling_isolation():
    """Changing sibling j's tokens must not change branch i's log-probs in the packed path (chunked or not)."""
    m = tiny_model(40).eval()
    prefix = tuple(range(200, 206)); a = (300, 301, 302, 303); b1 = (400, 401, 402); b2 = (900, 901, 902)
    out = {}
    for mode, chunk in (("packed", None), ("packed_chunked", CHUNK)):
        lps = []
        for b in (b1, b2):
            with torch.no_grad():
                bt = pack_shared(prefix, [a, b], dtype=torch.float64)
                lps.append(packed_logprobs(m, bt, temperature=1.0, chunk_bytes=chunk)[0][:4])
        out[mode] = {"max_abs_change_in_branch_a": float((lps[0] - lps[1]).abs().max())}
        out[mode]["pass"] = out[mode]["max_abs_change_in_branch_a"] == 0.0
    return out


def zero_variance_semantics():
    """TRL keeps zero-variance groups (A=0) inside the token normaliser; cheapRL's trainer drops them when beta=0
    and keeps them when beta>0. (a) beta=0: dropped == kept up to the exact factor N_all/N_kept (a step-size rescale);
    (b) beta>0: dropping would remove that group's KL gradient, so the trainer must keep it -> kept == reference."""
    case = make_case("zero_var_mix", 50, [5, 5], [[3, 4, 2, 5], [4, 4, 3, 2]], [[1, 1, 1, 1], [1, 0, 1, 0]],
                     beta=0.04, old_noise=0.2)
    groups, Nall = case["groups"], case["n_tokens"]
    Nkept = sum(sum(m) for m in groups[1]["masks"])
    out = {}
    for beta in (0.0, 0.04):
        m = tiny_model(50); ref_loss(m, groups, 1.0, 0.2, beta, Nall)[0].backward(); g_all = grads(m)
        m = tiny_model(50); cheap_loss(m, [groups[1]], 1.0, 0.2, beta, Nkept, "packed").backward(); g_drop = grads(m)
        m = tiny_model(50); cheap_loss(m, groups, 1.0, 0.2, beta, Nall, "packed").backward(); g_keep = grads(m)
        out[f"beta_{beta}"] = {
            "kept_vs_reference_rel": float((g_keep - g_all).norm() / g_all.norm()),
            "dropped_rescaled_vs_reference_rel": float((g_drop * Nkept / Nall - g_all).norm() / g_all.norm()),
            "N_all": Nall, "N_kept": Nkept}
    out["conclusion"] = ("beta=0: dropping is exact up to N_all/N_kept; beta>0: dropping changes the gradient "
                         "direction, keeping is exact")
    return out


def advantage_definitions():
    rows = []
    for R in ([1, 0, 0, 1], [1, 0, 0, 0, 0, 0, 0, 0], [0.5, 0.2, 0.9, 0.1, 0.7, 0.3], [1, 1, 1, 1], [1e6, -1e6, 3, 0]):
        t = torch.tensor(R, dtype=torch.float64)
        bessel = ((t - t.mean()) / (t.std(unbiased=True) + 1e-4)).tolist()
        pop_ref = ((t - t.mean()) / (t.std(unbiased=False) + 1e-4)).tolist()
        cheap = group_advantages(list(map(float, R)))
        rows.append({"rewards": R, "cheaprl": cheap, "population_std_reference": pop_ref, "trl_bessel": bessel,
                     "cheaprl_matches_population_ref": cheap is None and float(t.std()) == 0.0 or
                     (cheap is not None and max(abs(x - y) for x, y in zip(cheap, pop_ref)) < 1e-12),
                     "ratio_trl_over_cheaprl": None if cheap is None else
                     (bessel[0] / cheap[0] if cheap[0] else None)})
    return rows


def main():
    global MODEL_DIR
    from huggingface_hub import snapshot_download
    MODEL_DIR = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775",
                                  local_files_only=True, allow_patterns=["*.json", "*.txt"])
    import trl
    global CHUNK
    CHUNK = tiny_model(0).lm_head.weight.shape[0] * 4 * 2
    t0 = time.time()
    cases = [run_case(c) for c in CASES]
    res = {"tolerances": TOL, "trl_version": trl.__version__, "cases": cases,
           "optimizer_trajectory": optimizer_trajectory(), "grad_accumulation": grad_accumulation(),
           "sibling_isolation": sibling_isolation(), "advantage_definitions": advantage_definitions(),
           "zero_variance_semantics": zero_variance_semantics(),
           "seconds": round(time.time() - t0, 1),
           "env": {"torch": torch.__version__, "python": sys.version.split()[0]}}
    (OUT / "math_p5.json").write_text(json.dumps(res, indent=1, default=str))
    for c in cases:
        print(c["case"], {k: (f'{v["loss_rel_diff"]:.1e}', f'{v["grad_rel_l2"]:.1e}', v["pass"])
                          for k, v in c["results"].items()}, c.get("B_trl_error", ""))
    print("optimizer", {k: (f'{v["param_max_abs_diff"]:.1e}', v["pass"]) for k, v in res["optimizer_trajectory"].items()})
    print("accum", res["grad_accumulation"]); print("sibling", res["sibling_isolation"])
    print("zero-variance", res["zero_variance_semantics"])
    for r in res["advantage_definitions"]:
        print("adv", r["rewards"], r["cheaprl_matches_population_ref"], r["ratio_trl_over_cheaprl"])


if __name__ == "__main__":
    main()
