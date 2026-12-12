"""Shared helpers for the repair-milestone experiments (not production code)."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results" / "repair"
RESULTS.mkdir(parents=True, exist_ok=True)


def env_info() -> dict:
    import torch
    try:
        import transformers
        tv = transformers.__version__
    except Exception:
        tv = None
    return {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": tv,
            "threads": torch.get_num_threads(), "platform": platform.platform(),
            "cpu": platform.processor()}


def save(name: str, obj: dict) -> Path:
    p = RESULTS / name
    obj = dict(obj)
    obj.setdefault("env", env_info())
    obj.setdefault("saved_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p


def rss_mb() -> float:
    import psutil
    return psutil.Process(os.getpid()).memory_info().rss / 2**20
