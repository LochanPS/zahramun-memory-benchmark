#!/usr/bin/env python3
"""Import SQuAD v1.1 (dev) into the Track E harness item format.

SQuAD is a standard extractive-QA benchmark: question + a gold context paragraph
+ an answer span. That maps cleanly onto Track E:
  * gold_chunk    = the real gold paragraph
  * distractors   = real paragraphs from OTHER articles (topic-related noise)
  * noise_pool    = sentences from unrelated paragraphs
  * contradiction / staleness = synthesized by substituting a different plausible
    answer into a copy of the gold paragraph (these knobs are inherently
    synthetic — you cannot retrieve a passage that contradicts the gold unless
    you construct it). This is documented, not hidden.

Fetched from a raw.githubusercontent.com mirror (allowed by the environment
proxy; huggingface.co is not).

Usage:
    python scripts/track_e_import_squad.py --n 30 --out track_e/data/squad_subset.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re

import requests

SQUAD_URL = ("https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/"
             "master/dataset/dev-v1.1.json")
CA_BUNDLE = "/root/.ccr/ca-bundle.crt"


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 20]


def main():
    import os
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30, help="number of items to emit")
    p.add_argument("--max-answer-words", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="track_e/data/squad_subset.jsonl")
    p.add_argument("--url", default=SQUAD_URL)
    args = p.parse_args()

    verify = CA_BUNDLE if os.path.exists(CA_BUNDLE) else True
    print(f"fetching {args.url}")
    r = requests.get(args.url, verify=verify, timeout=60)
    r.raise_for_status()
    data = r.json()["data"]

    # Flatten: collect (title, context, question, answer) with short extractive answers.
    pool = []
    for article in data:
        title = article.get("title", "")
        for para in article["paragraphs"]:
            ctx = para["context"]
            for qa in para["qas"]:
                ans = qa["answers"][0]["text"].strip() if qa["answers"] else ""
                if not ans or len(ans.split()) > args.max_answer_words:
                    continue
                if ans not in ctx:
                    continue
                pool.append({"title": title, "context": ctx,
                             "question": qa["question"].strip(), "answer": ans})

    rng = random.Random(args.seed)
    rng.shuffle(pool)
    all_contexts = [e["context"] for e in pool]
    all_answers = list({e["answer"] for e in pool})

    # Pick n items from distinct articles where possible, for variety.
    chosen, seen_titles = [], set()
    for e in pool:
        if len(chosen) >= args.n:
            break
        if e["title"] in seen_titles and len(seen_titles) < args.n:
            continue
        seen_titles.add(e["title"])
        chosen.append(e)
    if len(chosen) < args.n:                      # top up if not enough distinct articles
        for e in pool:
            if len(chosen) >= args.n:
                break
            if e not in chosen:
                chosen.append(e)

    items = []
    for i, e in enumerate(chosen):
        gold = e["answer"]
        ctx = e["context"]
        # two distinct wrong answers not present in the gold paragraph
        wrongs = [a for a in all_answers if a != gold and a.lower() not in ctx.lower()]
        rng.shuffle(wrongs)
        contra_ans = wrongs[0] if wrongs else "an unrelated entity"
        stale_ans = next((a for a in wrongs[1:] if a != contra_ans), contra_ans)
        # synthesize contradiction / stale paragraphs by substituting the answer
        contra_chunk = re.sub(re.escape(gold), contra_ans, ctx, count=1)
        stale_chunk = re.sub(re.escape(gold), stale_ans, ctx, count=1)
        # real distractor paragraphs from other articles
        others = [c for c in all_contexts if c != ctx and gold.lower() not in c.lower()]
        rng.shuffle(others)
        distractors = others[:4]
        # noise = sentences from still-other paragraphs
        noise_src = others[4:8]
        noise_pool = []
        for c in noise_src:
            noise_pool += _sentences(c)[:1]
        noise_pool = noise_pool[:4] or ["This passage is unrelated to the question."]

        items.append({
            "id": f"squad{i}",
            "question": e["question"],
            "gold_answer": gold,
            "gold_chunk": ctx,
            "stale_answer": stale_ans,
            "stale_chunk": stale_chunk,
            "contradiction_answer": contra_ans,
            "contradiction_chunk": contra_chunk,
            "distractor_answer": contra_ans,
            "distractors": distractors,
            "noise_pool": noise_pool,
        })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} items -> {args.out}")
    print("example question:", items[0]["question"])
    print("example gold:", items[0]["gold_answer"])


if __name__ == "__main__":
    main()
