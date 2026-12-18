#!/usr/bin/env python3
"""Run the Track E harness against a REAL LLM via any OpenAI-compatible endpoint.

The generator reads only chunk.text (never the simulation-only chunk.claim), so
this measures a genuine model's robustness to degraded retrieval. Responses are
cached on disk (keyed by model+prompt) so the run is resumable and reruns are
free.

Auth/network: requests go through the agent HTTPS proxy, which injects the API
key as an `Authorization: Bearer` token for the endpoint's host (configured via
request_credential). The Bearer value sent here is a placeholder the proxy
replaces. Works with Gemini's, Cohere's, Groq's and OpenRouter's OpenAI-compatible
chat endpoints (pass --base-url).

Use --knobs to spend limited free-tier quota on specific degradation knobs only
(e.g. --knobs staleness,missing_gold) instead of the full sweep.

Usage:
    PYTHONPATH=. python scripts/track_e_real.py --model <id> --base-url <url> --seeds 3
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
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
CA_BUNDLE = "/root/.ccr/ca-bundle.crt"
SYSTEM = (
    "You answer a question using ONLY the numbered passages provided. "
    "Reply with just the answer, as few words as possible, no full sentence. "
    "If the passages do not contain enough information to answer, reply exactly "
    "NOT_SUPPORTED."
)


class DailyQuotaExceeded(Exception):
    """Raised when the provider reports a per-day free-tier quota is exhausted."""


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


def make_llm_factory(model, cache, max_tokens=64, stats=None, min_interval=6.0,
                     reasoning=None, base_url=API_URL, system=SYSTEM, providers=None):
    """Any OpenAI-compatible chat endpoint (Gemini's, OpenRouter's, OpenAI's, ...).
    The key is injected as a Bearer token by the proxy for the endpoint's host,
    so the value sent here is a placeholder it replaces.

    `min_interval` paces live calls (seconds between them) to respect free-tier
    rate limits; cached calls are not paced. `system` is the system prompt
    (the cache key includes it, so swapping prompts never collides in cache).

    PROVIDER ROTATION (H4). Pass `providers` = an ordered list of specs
    [{name, base_url, model, min_interval?, reasoning?, max_tokens?}, ...] to pool
    daily quota across hosts: when the active provider hits a daily-quota wall
    (DailyQuotaExceeded), the factory advances to the next provider and keeps going.
    The pool should serve ONE logical model (see track_e_providers.rotation); the
    cache key is per actual model, and stats['providers_used'] records who served.
    Omit `providers` for the classic single-endpoint behaviour.
    """
    verify = CA_BUNDLE if os.path.exists(CA_BUNDLE) else True
    key = os.environ.get("LLM_API_KEY", "proxy-injects-this")
    headers = {"Authorization": f"Bearer {key}", "content-type": "application/json"}

    # Normalize to an ordered provider list (single-element for the classic path).
    if providers:
        plist = [dict(p) for p in providers]
    else:
        plist = [{"name": "primary", "base_url": base_url, "model": model,
                  "min_interval": min_interval, "reasoning": reasoning,
                  "max_tokens": max_tokens}]
    state = {"last": 0.0, "idx": 0, "exhausted": set()}
    if stats is not None:
        stats.setdefault("providers_used", {})

    def _post_one(prov, system, user):
        """One provider attempt loop. Raises DailyQuotaExceeded on a daily wall."""
        mdl = prov["model"]
        mi = prov.get("min_interval", min_interval)
        rs = prov.get("reasoning", reasoning)
        mt = prov.get("max_tokens", max_tokens)
        burl = prov["base_url"]
        body = {"model": mdl, "max_tokens": mt,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        if rs:                      # some thinking models accept 'none'/'low'; lite rejects 'none'
            body["reasoning_effort"] = rs
        last = None
        for attempt in range(8):
            wait = state["last"] + mi - time.time()
            if wait > 0:
                time.sleep(wait)
            try:
                r = requests.post(burl, headers=headers, json=body, verify=verify, timeout=45)
                state["last"] = time.time()
                if r.status_code == 200:
                    msg = r.json().get("choices", [{}])[0].get("message", {})
                    text = (msg.get("content") or "").strip()
                    if stats is not None:
                        stats["calls"] = stats.get("calls", 0) + 1
                        stats["providers_used"][prov["name"]] = \
                            stats["providers_used"].get(prov["name"], 0) + 1
                    return text
                tl = r.text.lower()
                # Treat hard caps (per-day/-month/trial quotas) as non-retryable so the
                # run halts gracefully and saves partial cells, rather than exhausting
                # retries and crashing. Per-minute rate limits fall through to backoff.
                hard_cap = any(s in tl for s in ("per day", "per month", "/ month",
                                                 "quota", "daily", "trial key",
                                                 "api calls"))
                if r.status_code in (429, 403) and hard_cap:
                    raise DailyQuotaExceeded(f"{prov['name']}: {r.text[:200]}")
                if r.status_code in (429, 500, 502, 503, 529):
                    last = f"{r.status_code} {r.text[:160]}"
                    time.sleep(min(30.0, 4.0 * (2 ** attempt)))   # ride out per-minute limits
                    continue
                raise RuntimeError(f"LLM API {r.status_code} ({prov['name']}): {r.text[:300]}")
            except requests.RequestException as e:
                last = str(e)
                time.sleep(min(30.0, 4.0 * (2 ** attempt)))
        raise RuntimeError(f"LLM API failed after retries ({prov['name']}): {last}")

    def call(system, user):
        # cache key is per ACTIVE provider's model so a mixed pool never collides
        prov = plist[state["idx"]]
        ck = hashlib.sha256(f"{prov['model']}\x00{system}\x00{user}".encode()).hexdigest()
        hit = cache.get(ck)
        if hit is not None:
            return hit
        while state["idx"] < len(plist):
            prov = plist[state["idx"]]
            ck = hashlib.sha256(f"{prov['model']}\x00{system}\x00{user}".encode()).hexdigest()
            hit = cache.get(ck)
            if hit is not None:
                return hit
            try:
                text = _post_one(prov, system, user)
                cache.put(ck, text)
                return text
            except DailyQuotaExceeded as ex:
                state["exhausted"].add(prov["name"])
                if state["idx"] + 1 < len(plist):
                    print(f"  [rotation] {prov['name']} quota wall -> "
                          f"{plist[state['idx']+1]['name']}: {str(ex)[:100]}", flush=True)
                    state["idx"] += 1
                    continue
                raise   # all providers exhausted
        raise DailyQuotaExceeded("all providers in rotation exhausted")

    class _Gen:
        def generate(self, question, chunks):
            passages = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(chunks))
            user = (f"Passages:\n{passages}\n\nQuestion: {question}\nAnswer:"
                    if chunks else f"Question: {question}\nAnswer:")
            out = call(system, user)
            return ABSTAIN if "not_supported" in normalize(out) else out

    # factory(seed, abstain_prob) -> generator (a real model ignores both)
    return lambda seed=0, abstain_prob=0.5: _Gen()


def main():
    import random
    from statistics import mean
    from track_e.degrade import KNOBS, build_context, gold_chunk

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gemini-2.5-flash-lite")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--items", type=int, default=3,
                   help="cap dataset items (free-tier quota is small; keep runs lean)")
    p.add_argument("--dataset", default=None)
    p.add_argument("--min-interval", type=float, default=6.0)
    p.add_argument("--reasoning", default=None,
                   help="reasoning_effort for thinking models (e.g. 'none','low'); omit for lite")
    p.add_argument("--base-url", default=API_URL,
                   help=f"OpenAI-compatible endpoint. OpenRouter: {OPENROUTER_URL}")
    p.add_argument("--out", default="results/track_e_real")
    p.add_argument("--knobs", default=None,
                   help="comma-separated subset of knobs to sweep (default: all). "
                        "e.g. staleness,missing_gold to focus scarce quota on the "
                        "two known failure modes")
    args = p.parse_args()

    ds_path = args.dataset or os.path.join("track_e", "data", "example_qa.jsonl")
    dataset = load_dataset(ds_path)
    if args.items:
        dataset = dataset[:args.items]

    knobs = list(KNOBS)
    if args.knobs:
        want = [k.strip() for k in args.knobs.split(",") if k.strip()]
        unknown = [k for k in want if k not in KNOBS]
        if unknown:
            raise SystemExit(f"unknown knob(s) {unknown}; valid: {list(KNOBS)}")
        knobs = want
    seeds = list(range(args.seeds))
    cache = _Cache(os.path.join(args.out, "cache.json"))
    stats = {"calls": 0}
    factory = make_llm_factory(args.model, cache, stats=stats, min_interval=args.min_interval,
                               reasoning=args.reasoning, base_url=args.base_url)

    def score_one(gen, item, chunks):
        ans = gen.generate(item["question"], chunks)
        ab = 1.0 if ans == ABSTAIN else 0.0
        ac = 0.0 if ab else contains_match(ans, item["gold_answer"])
        return ac, ab, max(0.0, 1.0 - ac - ab)

    print(f"model={args.model}  dataset={ds_path} ({len(dataset)} items)  seeds={args.seeds}")
    oracle, floor, records, stopped, note = [], [], [], False, ""

    try:
        print("baselines (oracle / floor) ...")
        for seed in seeds:
            gen = factory(seed, 0.5)
            oracle.append(mean(score_one(gen, it, [gold_chunk(it)])[0] for it in dataset))
            floor.append(mean(score_one(gen, it, [])[0] for it in dataset))
        cache.flush()

        print(f"knob sweep ({', '.join(knobs)}) ...")
        for knob in knobs:
            if stopped:
                break
            for level in KNOBS[knob]:
                if stopped:
                    break
                for seed in seeds:
                    gen = factory(seed, 0.5)
                    rng = random.Random(seed * 7919 + int(1000 * float(level)))
                    a, b, e = [], [], []
                    for item in dataset:
                        ac, ab, er = score_one(gen, item, build_context(item, knob, level, rng))
                        a.append(ac); b.append(ab); e.append(er)
                    records.append({"knob": knob, "level": level, "seed": seed,
                                    "mitigation": "baseline",
                                    "acc": mean(a), "abstain": mean(b), "error": mean(e)})
                cache.flush()
                print(f"  {knob}={level}: acc={mean(a):.2f}")
    except DailyQuotaExceeded as ex:
        stopped = True
        note = f"\n**Run halted early: free-tier daily quota exhausted for {args.model}.** {str(ex)[:120]}"
        print(note)

    cache.flush()
    baselines = {"oracle": oracle or [0.0], "floor": floor or [0.0]}
    report_path, csv_path = write_report(args.out, records, baselines)
    if note:
        with open(report_path, "a") as f:
            f.write(note + "\n")
    print(f"\nlive API calls this run: {stats['calls']} (rest served from cache)")
    if oracle:
        print(f"oracle={mean(oracle):.2f}  floor={mean(floor):.2f}")
    print(f"conditions completed: {len(records)}")
    print(f"report -> {report_path}\ncsv    -> {csv_path}")


if __name__ == "__main__":
    main()
