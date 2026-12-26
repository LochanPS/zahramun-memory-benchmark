"""Applies the rules in PLAN4.md. python second_look/analyze_when.py"""
import glob, json, os
import numpy as np
rng = np.random.default_rng(0); QS = ("poor", "fair", "good"); out = {}
def ci(x): i = rng.integers(0, len(x), (10000, len(x))); return [round(float(v), 3) for v in (x.mean(), *np.percentile(x[i].mean(1), [2.5, 97.5]))]
for f in sorted(glob.glob("results/second_look/when/*.jsonl")):
    R = [json.loads(l) for l in open(f)]; pick = lambda r, p: r["options"][int(np.argmax(p))]; hit = lambda r, p: .25 if max(p) == min(p) else float(pick(r, p) == r["truth"])
    lg = lambda p: np.log(np.clip(p, 1e-6, 1))
    P = {q: np.array([hit(r, r["plain"][q][-1]) for r in R]) for q in QS}; B = {q: np.array([hit(r, lg(r["none"][q]) + lg(r["blind"]).sum(0)) for r in R]) for q in QS}
    first = {q: np.array([hit(r, r["none"][q]) for r in R]) for q in QS}; last = np.array([hit(r, r["blind"][-1]) for r in R])
    acc = {k: np.array([hit(r, r["note"][k]) for r in R]) for k in R[0]["note"]}; mean = lambda w, k: np.mean([acc[f"{w} {k} {q}"] for q in QS], 0)
    follow = {f"{w} {k} {q}": round(float(np.mean([pick(r, r["note"][f"{w} {k} {q}"]) == (r["truth"] if k == "right" else r["wrong"]) for r in R])), 3) for w in ("same", "other", "warned") for k in ("right", "wrong") for q in QS}
    base = {f"{k} {q}": round(float(np.mean([pick(r, r["none"][q]) == (r["truth"] if k == "right" else r["wrong"]) for r in R])), 3) for k in ("right", "wrong") for q in QS}
    out[os.path.basename(f)[:-6]] = dict(sites=len(R), by_first_view={q: dict(first=round(first[q].mean(), 3), plain=round(P[q].mean(), 3), blind=round(B[q].mean(), 3), blind_minus_plain=ci(B[q] - P[q])) for q in QS}, last_look_only=round(last.mean(), 3),
        gap_poor_minus_good=ci(B["poor"] - P["poor"] - B["good"] + P["good"]), wrong_note_other_minus_same=ci(mean("other", "wrong") - mean("same", "wrong")), wrong_note_warned_minus_same=ci(mean("warned", "wrong") - mean("same", "wrong")),
        right_note_warned_minus_same=ci(mean("warned", "right") - mean("same", "right")), answers_with_the_note=follow, same_answer_without_any_note=base)
rule = lambda k: {m: out[m][k][0] >= .10 and out[m][k][1] > 0 for m in out}
P = {"1 a bad first view does the damage": rule("gap_poor_minus_good"), "2 it is about the same place": rule("wrong_note_other_minus_same")}
small = [m for m in out if "gemma" not in m]; out["rules"] = {k: dict(per_model=v, passes=len(small) == 2 and all(v[m] for m in small)) for k, v in P.items()}
json.dump(out, open("results/second_look/summary_when.json", "w"), indent=1); print(json.dumps(out, indent=1))
