"""Applies rules 3 and 4 of PLAN4.md. python second_look/analyze_copy.py"""
import glob, json, os
import numpy as np
rng = np.random.default_rng(0); QS = ("poor", "good"); D = {}
pick = lambda o, p: None if max(p) == min(p) else o[int(np.argmax(p))]
for f in sorted(glob.glob("results/second_look/when/*.jsonl")):
    D[os.path.basename(f)[:-6]] = [dict(truth=r["truth"], wrong=r["wrong"], answer={**{f"none {q}": pick(r["options"], r["none"][q]) for q in QS}, **{k: pick(r["options"], p) for k, p in r["note"].items()}}) for r in map(json.loads, open(f))]
for f in sorted(glob.glob("results/second_look/when_b/*.jsonl")): D[os.path.basename(f)[:-6]] = [json.loads(l) for l in open(f)]
def ratio(R, sel, val, sel2=None, val2=None):
    """Share over cases, resampling sites. With a second pair, the difference of two shares."""
    n = len(R); k = rng.integers(0, n, (10000, n)); m = [np.array([[bool(fn(r, q)) for q in QS] for r in R], float) for fn in (sel, val, sel2 or sel, val2 or val)]
    def sh(s, v): c, t = s.sum(1), (s * v).sum(1); return t.sum() / max(c.sum(), 1), t[k].sum(1) / np.maximum(c[k].sum(1), 1)
    (a, A), (b, B) = sh(*m[:2]), sh(*m[2:]); v, V = (a, A) if val2 is None else (a - b, A - B)
    return dict(cases=int(m[0].sum()), value=round(float(v), 3), interval=[round(float(x), 3) for x in np.percentile(V, [2.5, 97.5])])
ans = lambda r, k: r["answer"][k]; right = lambda r, q: ans(r, f"none {q}") == r["truth"]; misread = lambda r, q: not right(r, q)
fw = lambda w: lambda r, q: ans(r, f"{w} wrong {q}") == r["wrong"]; fr = lambda w: lambda r, q: ans(r, f"{w} right {q}") == r["truth"]
out = {}
for m, R in D.items():
    e = dict(sites=len(R), wrong_note_wins_over_right_eyes={w: ratio(R, right, fw(w)) for w in ("same", "warned")}, right_note_rescues={w: ratio(R, misread, fr(w)) for w in ("same", "warned")}, rescue_lost_by_warning=ratio(R, misread, fr("same"), misread, fr("warned")))
    e["follows_wrong_note_poor_minus_good"] = {w: ratio(R, lambda r, q: q == "poor", fw(w), lambda r, q: q == "good", fw(w)) for w in ("same", "warned")}
    e["accuracy"] = {k: round(float(np.mean([r["answer"][k] == r["truth"] for r in R])), 3) for k in R[0]["answer"]}; out[m] = e
c = {m: e["wrong_note_wins_over_right_eyes"]["same"]["interval"][0] > .5 for m, e in out.items()}; w = {m: e["rescue_lost_by_warning"]["value"] >= .3 and e["rescue_lost_by_warning"]["interval"][0] > 0 for m, e in out.items()}
out["rules"] = {"3 copying": dict(per_model=c, general=len(c) == 3 and all(c.values())), "4 a warning is a switch": dict(per_model=w)}
json.dump(out, open("results/second_look/summary_copy.json", "w"), indent=1); print(json.dumps(out, indent=1))
