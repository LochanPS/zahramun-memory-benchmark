#!/usr/bin/env python3
"""Run the Track E harness against a REAL LLM (Anthropic Messages API).

The generator reads only chunk.text (never the simulation-only chunk.claim), so
this measures a genuine model's robustness to degraded retrieval. Responses are
cached on disk (keyed by model+prompt) so the run is resumable and reruns are
free.

Auth/network: requests go through the agent HTTPS proxy. The API key is injected
by the proxy for api.anthropic.com (configured via request_credential), so the
x-api-key value sent here is a placeholder the proxy replaces.

Usage:
    PYTHONPATH=. python scripts/track_e_real.py --model claude-haiku-5-5 --seeds 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from track_e.cli import load_dataset                     # noqa: E402
from track_e.generators import ABSTAIN                   # noqa: E402
from track_e.harness import run_baselines, run_sweep     # noqa: E402
from track_e.metrics import normalize                    # noqa: E402
from track_e.report import write_report                  # noqa: E402

API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
CA_BUNDLE = "/root/.ccr/ca-bundle.crt"
SYSTEM = (
    "You answer a question using ONLY the numbered passages provided. "
    "Reply with just the answer, as few words as possible, no full sentence. "
    "If the passages do not contain enough information to answer, reply exactly "
    "NOT_SUPPORTED."
)


def contains_match(pred: str, gold: str) -> float:
    """Lenient extractive match: gold phrase appears in the model's answer."""
    p, g = normalize(pred), normalize(gold)
    return 1.0 if g and g in p else 0.0


class _Cache:
    def __init__(self, path):
        self.path = path
        self.d = {}
        if os.path.exists(path):
            try:
                self.d = json.load(open(path))
            except Exception:
                self.d = {}
        self._since_save = 0

    def get(self, k):
        return self.d.get(k)

    def put(self, k, v):
        self.d[k] = v
        self._since_save += 1
        if self._since_save >= 10:
            self.flush()

    def flush(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        json.dump(self.d, open(self.path, "w"))
        self._since_save = 0


def make_llm_factory(model, cache, max_tokens=32, stats=None, min_interval=6.0):
    """OpenAI-compatible chat endpoint (Gemini's). Key is injected as a Bearer
    token by the proxy, so the value sent here is a placeholder it replaces.

    `min_interval` paces live calls (seconds between them) to respect free-tier
    rate limits; cached calls are not paced.
    """
    verify = CA_BUNDLE if os.path.exists(CA_BUNDLE) else True
    key = os.environ.get("GEMINI_API_KEY", "proxy-injects-this")
    headers = {"Authorization": f"Bearer {key}", "content-type": "application/json"}
    state = {"last": 0.0}

    def call(system, user):
        ck = hashlib.sha256(f"{model}\x00{system}\x00{user}".encode()).hexdigest()
        hit = cache.get(ck)
        if hit is not None:
            return hit
        body = {
            "model": model,
            "max_tokens": max_tokens,
            "reasoning_effort": "none",   # Gemini 3 flash is a thinking model; keep answers direct
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        last = None
        for attempt in range(8):
            wait = state["last"] + min_interval - time.time()
            if wait > 0:
                time.sleep(wait)
            try:
                r = requests.post(API_URL, headers=headers, json=body, verify=verify, timeout=60)
                state["last"] = time.time()
                if r.status_code == 200:
                    msg = r.json().get("choices", [{}])[0].get("message", {})
                    text = (msg.get("content") or "").strip()
                    if stats is not None:
                        stats["calls"] = stats.get("calls", 0) + 1
                    cache.put(ck, text)
                    return text
                if r.status_code in (429, 500, 502, 503, 529):
                    last = f"{r.status_code} {r.text[:160]}"
                    time.sleep(min(60.0, 5.0 * (2 ** attempt)))   # ride out per-minute limits
                    continue
                raise RuntimeError(f"LLM API {r.status_code}: {r.text[:300]}")
            except requests.RequestException as e:
                last = str(e)
                time.sleep(min(60.0, 5.0 * (2 ** attempt)))
        raise RuntimeError(f"LLM API failed after retries: {last}")

    class _Gen:
        def generate(self, question, chunks):
            passages = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(chunks))
            user = (f"Passages:\n{passages}\n\nQuestion: {question}\nAnswer:"
                    if chunks else f"Question: {question}\nAnswer:")
            out = call(SYSTEM, user)
            return ABSTAIN if "not_supported" in normalize(out) else out

    # factory(seed, abstain_prob) -> generator (a real model ignores both)
    return lambda seed=0, abstain_prob=0.5: _Gen()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gemini-3.8-flash")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--dataset", default=None)
    p.add_argument("--out", default="results/track_e_real")
    p.add_argument("--mitigations", action="store_true",
                   help="also run the context-filter mitigation (doubles API calls)")
    args = p.parse_args()

    ds_path = args.dataset or os.path.join("track_e", "data", "example_qa.jsonl")
    dataset = load_dataset(ds_path)
    seeds = range(args.seeds)
    cache = _Cache(os.path.join(args.out, "cache.json"))
    stats = {"calls": 0}
    factory = make_llm_factory(args.model, cache, stats=stats)

    print(f"model={args.model}  dataset={ds_path} ({len(dataset)} items)  seeds={args.seeds}")
    print("running oracle/floor baselines ...")
    baselines = run_baselines(dataset, seeds=seeds, gen_factory=factory, score_fn=contains_match)
    print("running knob sweep ...")
    base_records = run_sweep(dataset, seeds=seeds, gen_factory=factory, score_fn=contains_match)

    mit_by_name = None
    if args.mitigations:
        from track_e import mitigations
        mit_by_name = {"context_filter": run_sweep(
            dataset, seeds=seeds, mitigation=mitigations.CONTEXT_FILTER,
            gen_factory=factory, score_fn=contains_match)}

    cache.flush()
    report_path, csv_path = write_report(args.out, base_records, baselines, mit_by_name)
    from statistics import mean
    print(f"\nlive API calls this run: {stats['calls']} (rest served from cache)")
    print(f"oracle={mean(baselines['oracle']):.2f}  floor={mean(baselines['floor']):.2f}")
    print(f"report -> {report_path}\ncsv    -> {csv_path}")


if __name__ == "__main__":
    main()
