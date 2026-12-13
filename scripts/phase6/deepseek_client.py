"""DeepSeek inference comparison client (authorized inference only; no training).

Sends ONLY the synthetic benchmark text: the harness SYSTEM prompt and a task prompt (objective + observation of a
synthetic sandbox project). Nothing else from the host is read or transmitted. The key is read from the
DEEPSEEK_API_KEY environment variable that the user sets themselves; it is never logged, printed or stored.
If the variable is absent the comparison is BLOCKED (Client() raises).

  python scripts/phase6/deepseek_client.py estimate --split diag     # token/cost estimate, sends nothing
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")


class Blocked(RuntimeError):
    pass


class Client:
    def __init__(self, price_in_per_m=None, price_out_per_m=None):
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise Blocked("DEEPSEEK_API_KEY is not set: DeepSeek comparison BLOCKED")
        self._key = key
        # prices (USD per million tokens) must be supplied from the provider's current price page at run time
        self.pin = float(price_in_per_m or os.environ.get("DEEPSEEK_PRICE_IN", "nan"))
        self.pout = float(price_out_per_m or os.environ.get("DEEPSEEK_PRICE_OUT", "nan"))

    def _call(self, system, user, temperature, max_new):
        body = json.dumps({"model": MODEL, "messages": [{"role": "system", "content": system},
                                                        {"role": "user", "content": user}],
                           "temperature": temperature, "max_tokens": max_new, "stream": False}).encode()
        req = urllib.request.Request(BASE.rstrip("/") + "/chat/completions", data=body, method="POST",
                                     headers={"Authorization": "Bearer " + self._key, "Content-Type": "application/json"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.loads(r.read())
            except Exception as e:  # network/provider failure: infrastructure, never a wrong answer
                err = type(e).__name__
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"DeepSeek request failed after retries ({err}): infrastructure failure, not scored")

    def generate(self, prompts, system, k, temperature, max_new):
        outs, t0 = [], time.perf_counter()
        for p in prompts:
            for _ in range(k):
                d = self._call(system, p, temperature, max_new)
                u = d.get("usage", {})
                text = d["choices"][0]["message"]["content"] or ""
                fin = d["choices"][0].get("finish_reason")
                cost = (u.get("prompt_tokens", 0) * self.pin + u.get("completion_tokens", 0) * self.pout) / 1e6
                outs.append({"text": text, "gen_tokens": u.get("completion_tokens", 0), "truncated": fin == "length",
                             "cost_usd": cost, "prompt_tokens_provider": u.get("prompt_tokens")})
        return outs, time.perf_counter() - t0, [None] * len(prompts)


def estimate(split, k=1, out_tokens=400):
    sys.path.insert(0, os.path.dirname(__file__))
    from bench import load
    from env import SYSTEM
    ts = load(split)
    chars = sum(len(SYSTEM) + len(t.prompt) for t in ts) * k
    tin = chars / 3.5  # rough chars-per-token for code/English mixes
    return {"split": split, "requests": len(ts) * k, "approx_input_tokens": int(tin),
            "approx_output_tokens_upper": len(ts) * k * out_tokens}


if __name__ == "__main__":
    if sys.argv[1] == "estimate":
        print(json.dumps(estimate(sys.argv[sys.argv.index("--split") + 1]), indent=1))
