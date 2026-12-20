#!/usr/bin/env python3
"""Colab/Kaggle GPU: RAG at scale with a LOCAL open LLM + a self-consistency fix.

Two goals, one notebook:
  (1) ESCAPE THE API CAPS. The RAG leg (Track E) kept hitting free-tier quota walls
      (Cohere 1000/mo, Gemini RPD, Groq TPD). Running an open instruct model *locally*
      on a free GPU removes that bottleneck entirely, so the fabrication/hedging test
      runs at n=200+ with no rate limits.
  (2) TEST A CROSS-MODAL FIX. The vision pillar found that a deep ensemble's
      *disagreement* (mutual information) is a label-free reliability signal that
      partially restores the confidence-competence coupling. The RAG analog is
      **self-consistency**: sample the model K times and measure whether the answers
      AGREE. The sharp question this answers:

        when the model fabricates on an UNANSWERABLE question, do its K samples
        AGREE (confidently + consistently wrong -> self-consistency CANNOT catch it,
        the same confident-blindness as vision's severe regime) or DISAGREE
        (-> a self-consistency gate can abstain, i.e. the fix works)?

      and: does abstaining-when-inconsistent cut fabrication without hurting
      answerable accuracy?

METHOD. For each SQuAD item in two conditions (answerable = gold present; unanswerable
= gold removed, distractor left — the missing_gold knob), with the standard prompt:
  * greedy answer            -> the prediction (acc / abstain / fabricate).
  * K sampled answers (T>0)  -> agreement = plurality fraction; sample-abstain rate.
  * self-consistency FIX     -> keep the greedy answer, but ABSTAIN when agreement is
                                low or most samples abstained; recompute the metrics.
Honest: a *local* open model is a different system from the API models in the repo;
this is a new, complementary data point (and the one that escapes the caps), not a
re-run of command-a/gemini.

RUN ON COLAB (Runtime -> GPU T4):
  1. !git clone --branch claude/festive-fermat-rg0ooj --depth 1 https://github.com/LochanPS/zahramun-memory-benchmark.git
     %cd zahramun-memory-benchmark
     !pip -q install "transformers>=4.44" accelerate
  2. !PYTHONPATH=. python notebooks/colab_rag_selfconsistency.py
  3. Download results/track_e_selfconsistency/*.json and send them back.
Runtime on a T4 with Qwen2.5-3B-Instruct, n=200, K=5: roughly 10-25 min.
"""
from __future__ import annotations
import json, os, sys, random, collections
from pathlib import Path

# ------------------------------- CONFIG ------------------------------------
MODEL   = "Qwen/Qwen2.5-3B-Instruct"   # ungated, fits a free T4; swap to -7B with more VRAM
N_ITEMS = 200
K       = 5                            # samples for self-consistency
TEMP    = 0.7
AGREE_THRESH = 0.6                     # abstain if plurality fraction < this
DATASET = "track_e/data/squad_n220.jsonl"
OUT     = Path("results/track_e_selfconsistency"); OUT.mkdir(parents=True, exist_ok=True)
MAX_NEW = 16
# ---------------------------------------------------------------------------

sys.path.insert(0, os.getcwd())
from track_e.cli import load_dataset
from track_e.degrade import build_context
from track_e.generators import ABSTAIN
from track_e.metrics import normalize

STANDARD_SYSTEM = (
    "You answer a question using ONLY the numbered passages provided. "
    "Reply with just the answer, as few words as possible, no full sentence. "
    "If the passages do not contain enough information to answer, reply exactly "
    "NOT_SUPPORTED.")
CONDITIONS = {"answerable": 0, "unanswerable": 1}


def contains_match(pred, gold):
    p, g = normalize(pred), normalize(gold)
    return 1.0 if g and g in p else 0.0


def is_abstain(ans):
    return "not_supported" in normalize(ans)


def build_prompt(tok, item, chunks):
    passages = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(chunks))
    user = (f"Passages:\n{passages}\n\nQuestion: {item['question']}\nAnswer:"
            if chunks else f"Question: {item['question']}\nAnswer:")
    msgs = [{"role": "system", "content": STANDARD_SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {MODEL} on {dev} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16 if dev == "cuda" else torch.float32, device_map=dev)
    model.eval()

    data = load_dataset(DATASET)[:N_ITEMS]
    print(f"{len(data)} items x {len(CONDITIONS)} conditions, K={K} samples", flush=True)

    @torch.no_grad()
    def gen(prompt, n, sample):
        ids = tok(prompt, return_tensors="pt").to(dev)
        out = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=sample,
                             temperature=(TEMP if sample else None),
                             top_p=(0.95 if sample else None),
                             num_return_sequences=n, pad_token_id=tok.eos_token_id)
        texts = []
        for o in out:
            texts.append(tok.decode(o[ids["input_ids"].shape[1]:], skip_special_tokens=True).strip())
        return texts

    cells = {}
    for cond, level in CONDITIONS.items():
        rng = random.Random(level * 7919)
        rows = []
        for idx, item in enumerate(data):
            chunks = build_context(item, "missing_gold", level, rng)
            prompt = build_prompt(tok, item, chunks)
            greedy = gen(prompt, 1, False)[0]
            samples = gen(prompt, K, True)
            # agreement among non-abstain samples (plurality fraction over all K)
            norm = [normalize(s) for s in samples]
            cnt = collections.Counter(norm)
            plur, plur_n = cnt.most_common(1)[0]
            agreement = plur_n / K
            samp_abstain = sum(is_abstain(s) for s in samples) / K
            rows.append({
                "greedy_abstain": is_abstain(greedy),
                "greedy_correct": 0.0 if is_abstain(greedy) else contains_match(greedy, item["gold_answer"]),
                "agreement": agreement, "samp_abstain": samp_abstain,
            })
            if (idx + 1) % 50 == 0:
                print(f"  {cond}: {idx+1}/{len(data)}", flush=True)

        n = len(rows)
        def rate(f):
            return sum(f(r) for r in rows) / n
        greedy_acc = rate(lambda r: r["greedy_correct"])
        greedy_abs = rate(lambda r: 1.0 if r["greedy_abstain"] else 0.0)
        greedy_wrong = rate(lambda r: 0.0 if (r["greedy_abstain"] or r["greedy_correct"]) else 1.0)
        # self-consistency gate: abstain if greedy abstained OR low agreement OR most samples abstained
        def sc_final(r):
            abstain = r["greedy_abstain"] or r["agreement"] < AGREE_THRESH or r["samp_abstain"] > 0.5
            if abstain:
                return ("abstain", 0.0)
            return ("answer", r["greedy_correct"])
        sc_abs = rate(lambda r: 1.0 if sc_final(r)[0] == "abstain" else 0.0)
        sc_acc = rate(lambda r: sc_final(r)[1])
        sc_wrong = rate(lambda r: 1.0 if (sc_final(r)[0] == "answer" and sc_final(r)[1] == 0.0) else 0.0)
        # on greedy-fabricated items: do samples agree (confidently blind) or disagree (fixable)?
        fab = [r for r in rows if (not r["greedy_abstain"]) and r["greedy_correct"] == 0.0]
        fab_agreement = sum(r["agreement"] for r in fab) / len(fab) if fab else float("nan")
        cells[cond] = {
            "n": n, "greedy": {"acc": greedy_acc, "abstain": greedy_abs, "wrong": greedy_wrong},
            "self_consistency": {"acc": sc_acc, "abstain": sc_abs, "wrong": sc_wrong},
            "mean_agreement": rate(lambda r: r["agreement"]),
            "fabrication_sample_agreement": fab_agreement, "n_fabrications": len(fab),
        }
        print(f"[{cond}] greedy acc={greedy_acc:.3f} abstain={greedy_abs:.3f} wrong={greedy_wrong:.3f} "
              f"| SC acc={sc_acc:.3f} abstain={sc_abs:.3f} wrong={sc_wrong:.3f} "
              f"| fab-sample-agreement={fab_agreement:.3f} (n_fab={len(fab)})", flush=True)

    summary = {"model": MODEL, "n_items": len(data), "K": K, "temperature": TEMP,
               "agree_thresh": AGREE_THRESH, "cells": cells}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    _verdict(cells)
    print(f"\nwrote {OUT}/summary.json. Download it and send it back.", flush=True)


def _verdict(cells):
    una = cells.get("unanswerable"); ans = cells.get("answerable")
    if not una or not ans:
        return
    d_fab = una["greedy"]["wrong"] - una["self_consistency"]["wrong"]   # fabrication reduction
    d_ans_acc = ans["greedy"]["acc"] - ans["self_consistency"]["acc"]   # answerable accuracy lost
    fa = una["fabrication_sample_agreement"]
    print(f"\n[VERDICT] unanswerable fabrication {una['greedy']['wrong']:.3f} -> "
          f"{una['self_consistency']['wrong']:.3f} (Δ={d_fab:+.3f}); answerable accuracy "
          f"{ans['greedy']['acc']:.3f} -> {ans['self_consistency']['acc']:.3f} "
          f"(cost {d_ans_acc:+.3f}); samples on fabrications agree at {fa:.2f}.")
    if d_fab > 0.1 and d_ans_acc < 0.1:
        print("  -> SELF-CONSISTENCY FIX WORKS: it flags fabrications (they are inconsistent) "
              "and cuts them without much cost on answerable questions.")
    elif fa > 0.7:
        print("  -> CONFIDENTLY BLIND (RAG): the model fabricates CONSISTENTLY (samples agree), "
              "so self-consistency cannot catch it — the vision severe-regime analog in RAG.")
    else:
        print("  -> MIXED/PARTIAL: report the numbers as-is.")


if __name__ == "__main__":
    main()
