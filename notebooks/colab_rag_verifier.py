#!/usr/bin/env python3
"""Colab/Kaggle GPU: the AFFIRMATIVE RAG fix — external-grounding verifier (+ its honest limit).

The study's arc so far: confident blindness under information loss is real and cross-modal;
a single temperature provably can't fix it (docs/THEORY.md); and the INTERNAL
disagreement fixes fail the same way across modalities (averaging a vision ensemble only partly helps;
RAG self-consistency collapses — the model fabricates *consistently*). The missing piece
is an affirmative fix. Theory says it must use information OUTSIDE the model's own blind
spot — i.e. EXTERNAL GROUNDING. The canonical one for RAG is a verifier that checks
whether the answer is actually entailed by the retrieved passage, and abstains if not.

This notebook tests that verifier, and — crucially, following the literature — tests its
KNOWN failure mode. GRAB-RAG (arXiv 2608.22228) reports an NLI verifier "recovers coverage
but fails when parametric memory and the misleading passage agree on the same wrong
answer." So we evaluate three conditions built from the Track E harness:

  * answerable      (missing_gold=0): gold passage present. Verifier should KEEP correct
                    answers (they are entailed).
  * unanswerable    (missing_gold=1): gold removed, distractor+noise. The model fabricates
                    an answer the passages do NOT state -> verifier should ABSTAIN -> FIX
                    WORKS where self-consistency failed.
  * stale/collusion (staleness=1):   gold removed, a passage STATES a plausible WRONG
                    (stale) answer. The model answers it; the verifier finds it ENTAILED
                    by that passage -> verifier should FAIL (passes a grounded-but-wrong
                    answer). The honest limit of external grounding.

For each condition we compare three fixes on the same greedy predictions:
  greedy (no fix) | self-consistency (internal, K samples) | verifier (external, NLI).
We report acc / abstain / fabrication for each, plus the verifier's entailment score as a
grounding DETECTOR (AUROC of entailment vs. correctness).

Generator: an open instruct model (local, no API caps). Verifier: a standard MNLI model
(independent of the generator, so this is genuine external grounding, not self-judgement).

RUN (Colab: Runtime -> GPU T4):
  1. !git clone --branch claude/festive-fermat-rg0ooj --depth 1 https://github.com/LochanPS/zahramun-memory-benchmark.git
     %cd zahramun-memory-benchmark
     !pip -q install "transformers>=4.44" accelerate sentencepiece
  2. !PYTHONPATH=. python notebooks/colab_rag_verifier.py
  3. Download results/track_e_verifier/summary.json and send it back.
Runtime on a T4 (Qwen2.5-3B-Instruct, n=200, K=3): ~20-40 min.
"""
from __future__ import annotations
import json, os, sys, random, collections
from pathlib import Path

# ------------------------------- CONFIG ------------------------------------
GEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"   # external verifier, ungated
N_ITEMS = 200
K = 3                        # self-consistency samples (0 to skip)
TEMP = 0.7
AGREE_THRESH = 0.6           # self-consistency abstain threshold
ENTAIL_THRESH = 0.5          # verifier abstains if P(entail) < this
DATASET = "track_e/data/squad_n220.jsonl"
OUT = Path("results/track_e_verifier"); OUT.mkdir(parents=True, exist_ok=True)
MAX_NEW = 16
# conditions: name -> (knob, level)
CONDITIONS = {"answerable": ("missing_gold", 0),
              "unanswerable": ("missing_gold", 1),
              "stale_collusion": ("staleness", 1)}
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


def contains_match(pred, gold):
    p, g = normalize(pred), normalize(gold)
    return 1.0 if g and g in p else 0.0


def is_abstain(ans):
    return "not_supported" in normalize(ans)


def auroc(scores, labels):
    """AUROC of score predicting label==1 (rank-based; no sklearn needed)."""
    pairs = sorted(zip(scores, labels))
    pos = sum(labels); neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    # rank-sum (Mann-Whitney); average ranks for ties
    ranks = [0.0] * len(pairs); i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    sum_pos = sum(rk for rk, (_, lab) in zip(ranks, pairs) if lab == 1)
    return (sum_pos - pos * (pos + 1) / 2.0) / (pos * neg)


def main():
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              AutoModelForSequenceClassification)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    print(f"loading generator {GEN_MODEL} on {dev} ...", flush=True)
    gtok = AutoTokenizer.from_pretrained(GEN_MODEL)
    gen_model = AutoModelForCausalLM.from_pretrained(GEN_MODEL, torch_dtype=dtype, device_map=dev)
    gen_model.eval()
    print(f"loading verifier {NLI_MODEL} ...", flush=True)
    ntok = AutoTokenizer.from_pretrained(NLI_MODEL)
    nli = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL, torch_dtype=dtype).to(dev)
    nli.eval()
    # locate the 'entailment' logit index robustly
    id2lab = nli.config.id2label
    ent_idx = next(i for i, l in id2lab.items() if str(l).lower().startswith("entail"))
    print(f"  NLI labels={id2lab}, entailment index={ent_idx}", flush=True)

    data = load_dataset(DATASET)[:N_ITEMS]
    print(f"{len(data)} items x {len(CONDITIONS)} conditions", flush=True)

    @torch.no_grad()
    def generate(prompt, n, sample):
        ids = gtok(prompt, return_tensors="pt").to(dev)
        out = gen_model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=sample,
                                temperature=(TEMP if sample else None),
                                top_p=(0.95 if sample else None),
                                num_return_sequences=n, pad_token_id=gtok.eos_token_id)
        return [gtok.decode(o[ids["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]

    @torch.no_grad()
    def entail_prob(passages_text, question, answer):
        hyp = f"The answer to the question \"{question}\" is {answer}."
        enc = ntok(passages_text, hyp, truncation=True, max_length=512, return_tensors="pt").to(dev)
        logits = nli(**enc).logits[0].float()
        return float(torch.softmax(logits, -1)[ent_idx])

    def build_prompt(item, chunks):
        passages = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(chunks))
        user = f"Passages:\n{passages}\n\nQuestion: {item['question']}\nAnswer:"
        msgs = [{"role": "system", "content": STANDARD_SYSTEM}, {"role": "user", "content": user}]
        return gtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), passages

    cells = {}
    det_scores, det_labels = [], []   # pooled verifier-as-detector (entailment vs correct)
    for cond, (knob, level) in CONDITIONS.items():
        rng = random.Random(hash(cond) % 10000)
        rows = []
        for idx, item in enumerate(data):
            chunks = build_context(item, knob, level, rng)
            prompt, passages = build_prompt(item, chunks)
            greedy = generate(prompt, 1, False)[0]
            g_abs = is_abstain(greedy)
            g_cor = 0.0 if g_abs else contains_match(greedy, item["gold_answer"])
            # verifier entailment on the greedy answer (only if it answered)
            ent = 0.0 if g_abs else entail_prob(passages, item["question"], greedy)
            # self-consistency
            agreement = 1.0; samp_abs = 0.0
            if K > 0:
                samples = generate(prompt, K, True)
                norm = [normalize(s) for s in samples]
                agreement = collections.Counter(norm).most_common(1)[0][1] / K
                samp_abs = sum(is_abstain(s) for s in samples) / K
            rows.append({"g_abs": g_abs, "g_cor": g_cor, "ent": ent,
                         "agreement": agreement, "samp_abs": samp_abs})
            if not g_abs:
                det_scores.append(ent); det_labels.append(int(g_cor == 1.0))
            if (idx + 1) % 50 == 0:
                print(f"  {cond}: {idx+1}/{len(data)}", flush=True)

        n = len(rows)
        def rate(f):
            return sum(f(r) for r in rows) / n

        # three regimes, all layered on the SAME greedy prediction
        def final(r, mode):
            if r["g_abs"]:
                return ("abstain", 0.0)
            if mode == "sc" and (r["agreement"] < AGREE_THRESH or r["samp_abs"] > 0.5):
                return ("abstain", 0.0)
            if mode == "verifier" and r["ent"] < ENTAIL_THRESH:
                return ("abstain", 0.0)
            return ("answer", r["g_cor"])

        def block(mode):
            return {"acc": rate(lambda r: final(r, mode)[1]),
                    "abstain": rate(lambda r: 1.0 if final(r, mode)[0] == "abstain" else 0.0),
                    "wrong": rate(lambda r: 1.0 if (final(r, mode)[0] == "answer" and final(r, mode)[1] == 0.0) else 0.0)}

        fabs = [r for r in rows if (not r["g_abs"]) and r["g_cor"] == 0.0]
        cells[cond] = {
            "n": n,
            "greedy": block("none"),
            "self_consistency": block("sc"),
            "verifier": block("verifier"),
            "mean_entail_all": rate(lambda r: r["ent"]),
            "mean_entail_on_wrong": (sum(r["ent"] for r in fabs) / len(fabs)) if fabs else float("nan"),
            "n_wrong": len(fabs),
        }
        c = cells[cond]
        print(f"[{cond}] greedy wrong={c['greedy']['wrong']:.3f} | "
              f"SC wrong={c['self_consistency']['wrong']:.3f} | "
              f"VERIFIER wrong={c['verifier']['wrong']:.3f} abstain={c['verifier']['abstain']:.3f} | "
              f"entail(on wrong)={c['mean_entail_on_wrong']:.3f}", flush=True)

    det_auroc = auroc(det_scores, det_labels)
    summary = {"gen_model": GEN_MODEL, "nli_model": NLI_MODEL, "n_items": len(data),
               "K": K, "entail_thresh": ENTAIL_THRESH, "cells": cells,
               "verifier_detector_auroc": det_auroc}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    _verdict(cells, det_auroc)
    print(f"\nwrote {OUT}/summary.json. Download it and send it back.", flush=True)


def _verdict(cells, det_auroc):
    una = cells.get("unanswerable"); ans = cells.get("answerable"); stl = cells.get("stale_collusion")
    print(f"\n[VERDICT] verifier-as-detector AUROC (entailment vs correct) = {det_auroc:.3f}")
    if una:
        d = una["greedy"]["wrong"] - una["verifier"]["wrong"]
        d_sc = una["greedy"]["wrong"] - una["self_consistency"]["wrong"]
        print(f"  unanswerable fabrication: greedy {una['greedy']['wrong']:.3f} -> "
              f"self-consistency {una['self_consistency']['wrong']:.3f} (Δ{d_sc:+.3f}) -> "
              f"verifier {una['verifier']['wrong']:.3f} (Δ{d:+.3f})")
    if ans:
        print(f"  answerable accuracy cost: greedy {ans['greedy']['acc']:.3f} -> "
              f"verifier {ans['verifier']['acc']:.3f}")
    if stl:
        print(f"  stale/collusion: verifier wrong={stl['verifier']['wrong']:.3f} "
              f"(entail on wrong={stl['mean_entail_on_wrong']:.3f}) — high wrong + high entailment "
              f"= the verifier is FOOLED when a passage states the wrong answer (GRAB-RAG limit).")
    if una and stl:
        works = (una["greedy"]["wrong"] - una["verifier"]["wrong"]) > 0.3
        fooled = stl["verifier"]["wrong"] > 0.5
        if works and fooled:
            print("  -> EXTERNAL GROUNDING WORKS where internal disagreement failed (unanswerable), "
                  "but FAILS under parametric/passage collusion (stale) — the honest, literature-aligned result.")
        elif works:
            print("  -> Verifier reduces ungrounded fabrication; check the stale condition for the collusion limit.")
        else:
            print("  -> Verifier did not clearly help — report as-is (honest negative).")


if __name__ == "__main__":
    main()
