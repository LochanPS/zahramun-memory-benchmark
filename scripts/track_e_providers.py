#!/usr/bin/env python3
"""Track E provider registry + rotation helpers (H4).

The cross-modal RAG leg (Track E) needs n>=200 real-model items per condition. Free
provider quotas are small and per-day, so this module centralizes the known-good
OpenAI-compatible endpoints and lets a run ROTATE across providers that serve the
*same logical model* when one hits a 429 / daily-quota wall.

KEY HANDLING. Auth goes through the agent HTTPS proxy, which injects one API key per
*host* (configured via request_credential) and rewrites the Authorization header.
So:
  * The Bearer value the client sends is a placeholder the proxy replaces.
  * "one key each across several providers" (the handoff phrasing) = one injected key
    per host; capacity is pooled by rotating across HOSTS, not by stacking many keys
    on one host.
  * LLM_API_KEY, LLM_API_KEY_2, ... are read only to *report* what the caller set;
    they are not required (the proxy supplies the real key). `env_keys()` lists them.

HONESTY. A rotation pool must serve ONE logical model, otherwise mixing providers
would silently change the system under test. The registry entries below are grouped
by model; `rotation()` refuses to mix different model ids unless `allow_mixed=True`
(used only for a deliberate capacity pool of nominally-equivalent open weights, and
then recorded in the output provenance).

All endpoints + model ids here were probed live and returned HTTP 200 on
2026-12-18 through this environment's proxy.
"""
from __future__ import annotations

import os

COHERE_URL = "https://api.cohere.ai/compatibility/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GITHUB_URL = "https://models.github.ai/inference/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# name -> provider spec. min_interval paces live calls (seconds) to respect the
# provider's requests-per-minute free-tier limit; tune up if you see 429s.
PROVIDERS = {
    # --- headline models (each single-provider; rotation adds no capacity for these) ---
    "cohere": {   # "confidently blind" headline
        "host": "api.cohere.ai", "base_url": COHERE_URL,
        "model": "command-a-03-2025", "min_interval": 3.5, "reasoning": None,
    },
    "gemini": {   # "hedger" headline
        "host": "generativelanguage.googleapis.com", "base_url": GEMINI_URL,
        "model": "gemini-3.5-flash-lite", "min_interval": 4.0, "reasoning": None,
    },
    # --- additional real models for cross-model breadth (user-supplied keys) ---
    "groq": {     # Qwen on Groq: generous daily quota, fast
        "host": "api.groq.com", "base_url": GROQ_URL,
        "model": "qwen/qwen3.8-27b", "min_interval": 2.2, "reasoning": None,
    },
    "groq-gptoss": {   # open reasoning model; needs a reasoning budget + more tokens
        "host": "api.groq.com", "base_url": GROQ_URL,
        "model": "openai/gpt-oss-120b", "min_interval": 2.5, "reasoning": "low",
        "max_tokens": 512,
    },
    "github": {   # GitHub Models (gpt-4o-mini): small daily cap, good as a cross-check
        "host": "models.github.ai", "base_url": GITHUB_URL,
        "model": "openai/gpt-4o-mini", "min_interval": 4.0, "reasoning": None,
    },
}


def get(name: str) -> dict:
    if name not in PROVIDERS:
        raise KeyError(f"unknown provider {name!r}; known: {sorted(PROVIDERS)}")
    return dict(PROVIDERS[name], name=name)


def rotation(names, allow_mixed: bool = False):
    """Build an ordered list of provider specs for a rotation pool.

    Refuses to mix different model ids unless allow_mixed (capacity pool of
    nominally-equivalent weights). Returns [spec, ...] in the given order.
    """
    specs = [get(n) for n in names]
    models = {s["model"] for s in specs}
    if len(models) > 1 and not allow_mixed:
        raise ValueError(
            f"rotation pool mixes models {sorted(models)}; a reported model must be "
            "one system. Pass allow_mixed=True only for a deliberate capacity pool of "
            "equivalent weights (recorded in provenance).")
    return specs


def env_keys():
    """List the LLM_API_KEY* environment variables that are set (informational only;
    the proxy injects the real key per host)."""
    out = []
    for k in ["LLM_API_KEY"] + [f"LLM_API_KEY_{i}" for i in range(2, 9)]:
        if os.environ.get(k):
            out.append(k)
    return out


if __name__ == "__main__":
    print("Track E providers (probed 200 OK through proxy 2026-12-18):")
    for n, s in PROVIDERS.items():
        print(f"  {n:12s} {s['model']:24s} {s['base_url']}")
    print("env keys set:", env_keys() or "(none; proxy injects per host)")
