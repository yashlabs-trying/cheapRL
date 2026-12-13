"""One resumable Phase 5 qualification runner. Each stage writes results/phase5/.done/<stage> on success and is
skipped afterwards (delete the marker to rerun). Stages run sequentially: never two heavyweight jobs at once.
  python scripts/phase5/qualify_p5.py            run every pending stage
  python scripts/phase5/qualify_p5.py list       show stage status
  python scripts/phase5/qualify_p5.py STAGE...   run the named stages (even if done)
TRL stages use ../competitors/.venv-trl; vLLM stages run inside WSL (~/vllm-qual/.venv). Nothing is pushed."""
from __future__ import annotations
import subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
P5 = ROOT / "scripts" / "phase5"
R = ROOT / "results" / "phase5"
DONE = R / ".done"
PY = sys.executable
TRLPY = str(ROOT.parent / "competitors" / ".venv-trl" / "Scripts" / "python.exe")
WSL_ROOT = "/mnt/c" + str(ROOT).replace("\\", "/")[2:]
VLLM = "LD_LIBRARY_PATH=$HOME/vllm-qual/numa/x/usr/lib/x86_64-linux-gnu ~/vllm-qual/.venv/bin/python"  # user-space libnuma (Phase 4 setup)
P4 = R / "phase4_src"  # read-only export of commit 165c9b9 (baseline reproduction), created by stage p4_export


def wait_for_memory(mb=3000, max_s=3600):
    """Never start a model job without headroom: wait (bounded) for `mb` MB of available RAM."""
    import psutil
    t0 = time.time()
    while psutil.virtual_memory().available >> 20 < mb and time.time() - t0 < max_s:
        time.sleep(20)
    print(f"[mem] available {psutil.virtual_memory().available >> 20} MB after {time.time() - t0:.0f}s wait", flush=True)


def sh(*a):
    wait_for_memory()
    print("$", " ".join(map(str, a)), flush=True)
    subprocess.run([str(x) for x in a], cwd=ROOT, check=True)


def wsl(cmd):
    sh("wsl", "-d", "Ubuntu", "--", "bash", "-lc", cmd)


def e2e(tag, *extra, py=PY, script=P5 / "e2e_p5.py", reps=5):
    for i in range(reps):
        sh(py, script, "--out", R / "e2e" / f"{tag}_r{i}", *extra)


def p4_export():
    import zipfile
    if (P4 / "cheaprl").exists():
        return
    P4.mkdir(parents=True, exist_ok=True)
    z = R / "phase4_src.zip"
    subprocess.run(["git", "archive", "--format=zip", "-o", str(z), "165c9b9"], cwd=ROOT, check=True)
    zipfile.ZipFile(z).extractall(P4)
    z.unlink()


STAGES = {
    "arch_before": lambda: None,  # recorded at the start of Phase 5 (results/phase5/arch_before.json)
    "pytest": lambda: sh(PY, "-m", "pytest", "-o", "addopts=", "-q", "-m", "not slow and not model", "tests"),
    "pytest_model": lambda: sh(PY, "-m", "pytest", "-o", "addopts=", "-q", "-m", "slow or model", "tests"),
    "security": lambda: sh(PY, P5 / "security_p5.py"),
    "cache_adversarial": lambda: sh(PY, P5 / "cache_adversarial_p5.py"),
    "math": lambda: sh(TRLPY, P5 / "math_p5.py"),
    "rollout": lambda: sh(PY, P5 / "rollout_bench.py"),
    "compact": lambda: sh(PY, P5 / "compact_bench.py"),
    "memory": lambda: sh(PY, P5 / "memory_p5.py"),
    "cache_bench": lambda: sh(PY, P5 / "cache_bench_p5.py"),
    "blind_audit": lambda: sh(PY, P5 / "blind_tasks.py", "audit"),
    "p4_export": lambda: p4_export(),
    "e2e_phase4": lambda: [sh(PY, P4 / "scripts" / "qualification" / "grpo_freetext.py", "--system", "repaired",
                              "--steps", 4, "--out", R / "e2e" / f"phase4_repaired_r{i}") for i in range(5)],
    "e2e_phase4_b4": lambda: [sh(PY, P4 / "scripts" / "qualification" / "grpo_freetext.py", "--system", "repaired",
                                 "--steps", 4, "--prompts_per_step", 4, "--out", R / "e2e" / f"phase4_repaired_b4_r{i}")
                              for i in range(3)],
    "e2e_phase5": lambda: e2e("phase5", "--steps", "4", "--prompts_per_step", "1", "--kl_every", "1"),
    "e2e_trl": lambda: [sh(TRLPY, ROOT / "scripts" / "qualification" / "trl_grpo_freetext.py", "--steps", 4,
                           "--out", R / "e2e" / f"trl_matched_r{i}") for i in range(5)],
    "e2e_phase5_batched": lambda: e2e("phase5_b4", "--steps", "4", "--prompts_per_step", "4", "--kl_every", "1", reps=3),
    "e2e_phase5_dyn": lambda: e2e("phase5_b4_dyn", "--steps", "4", "--prompts_per_step", "4", "--kl_every", "1",
                                  "--dynamic_sampling", "true", reps=3),
    "vllm_lora": lambda: (sh(PY, P5 / "vllm_lora.py", "prepare"),
                          wsl(f"{VLLM} {WSL_ROOT}/scripts/phase5/vllm_lora.py run"),
                          sh(PY, P5 / "vllm_lora.py", "compare")),
    "passk_dev": lambda: sh(PY, P5 / "passk_p5.py", "--split", "dev", "--n_tasks", "20"),
    "passk_train": lambda: sh(PY, P5 / "passk_p5.py", "--split", "train", "--n_tasks", "20"),
    "eval_dev_base": lambda: sh(PY, P5 / "eval_p5.py", "--split", "dev", "--tag", "base"),
    "eval_blind_base": lambda: sh(PY, P5 / "eval_p5.py", "--split", "blind", "--tag", "base"),
    # stability pilot (NOT a learning claim): one seed, 20 steps; dev evaluated only at the predeclared final step
    "pilot": lambda: (sh(PY, P5 / "e2e_p5.py", "--out", R / "learning" / "pilot_D_s0", "--steps", "20",
                         "--prompts_per_step", "4", "--lr", "2e-5", "--kl_every", "5"),
                      sh(PY, P5 / "eval_p5.py", "--split", "dev", "--tag", "pilot_D_s0_step20",
                         "--adapter", R / "learning" / "pilot_D_s0" / "state.pt")),
    "gpu": lambda: sh(PY, P5 / "gpu_bench.py"),
    "arch_after": lambda: sh(PY, P5 / "arch_metrics.py", "after"),
}


def main(args):
    DONE.mkdir(parents=True, exist_ok=True)
    if args[:1] == ["list"]:
        for s in STAGES:
            print(("done   " if (DONE / s).exists() else "pending"), s)
        return
    names = args or [s for s in STAGES if not (DONE / s).exists()]
    for s in names:
        t0 = time.time()
        print(f"== {s}", flush=True)
        STAGES[s]()
        (DONE / s).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {time.time() - t0:.0f}s\n")


if __name__ == "__main__":
    main(sys.argv[1:])
