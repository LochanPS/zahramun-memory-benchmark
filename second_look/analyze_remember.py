"""Applies the rules in PLAN7.md. python second_look/analyze_remember.py"""
import glob, json, os
import numpy as np
from collections import Counter
rng = np.random.default_rng(0); TEMP = json.load(open("second_look/temps.json")); out = {}; QS = ("poor", "good")
r3 = lambda v: [round(float(x), 3) for x in v]
for f in sorted(glob.glob("results/second_look/remember/*.jsonl")):
    m = os.path.basename(f)[:-6]; R = [json.loads(l) for l in open(f)]; n = len(R); ix = rng.integers(0, n, (10000, n)); T = TEMP[m]
    ci = lambda x: r3((x.mean(), *np.percentile(x[ix].mean(1), [2.5, 97.5])))
    got = lambda r, a: .25 if a is None else float(a == r["truth"])
    def total(r, q, w=True):
        L = sum(np.log(np.clip(v["p"], 1e-6, 1)) / (T[k] if w else 1) for v, k in zip([r["none"][q]] + r["blind"], [q] + r["later"])); return None if np.ptp(L) < 1e-9 else r["options"][int(np.argmax(L))]
    def vote(r, q): a = [v["a"] for v in [r["none"][q]] + r["blind"] if v["a"]]; c = Counter(a); return max(reversed(a), key=lambda v: c[v]) if a else None
    way = {"first": lambda r, q: r["none"][q]["a"], "last": lambda r, q: r["blind"][-1]["a"], "vote": vote, "equal": lambda r, q: total(r, q, False), "weighed": total,
           **{k: (lambda r, q, k=k: r["own"][f"{k} {q}"][-1]["a"]) for k in ("plain", "number", "words")}}
    S = {w: {q: np.array([got(r, g(r, q)) for r in R]) for q in QS} for w, g in way.items()}
    def copies(k):
        """When the note read differs from the no-note answer to the same picture: share that repeats the note, by what the note's view was."""
        c = {v: [0, 0] for v in QS}
        for r in R:
            for q in QS:
                note = r["none"][q]["a"]
                for t, s in enumerate(r["own"][f"{k} {q}"]):
                    if note and r["blind"][t]["a"] != note: c[s["view"]][0] += s["a"] == note; c[s["view"]][1] += 1
                    note = s["a"]
        return {v: [round(a / max(b, 1), 3), b] for v, (a, b) in c.items()}
    d = lambda a, b, q: ci(S[a][q] - S[b][q])
    out[m] = dict(sites=n, accuracy={q: {w: round(float(S[w][q].mean()), 3) for w in way} for q in QS}, **{f"{a}_minus_{b}": {q: d(a, b, q) for q in QS} for a, b in (("number", "plain"), ("words", "plain"), ("number", "weighed"), ("words", "number"), ("weighed", "plain"))},
                  follows_note_against_picture={k: copies(k) for k in ("plain", "number", "words")}, no_answer=sum(v["a"] is None for r in R for v in [*r["none"].values(), *r["blind"], *sum(r["own"].values(), [])]))
rule = lambda t: {m: bool(t(e)) for m, e in out.items()}
res = {"1 a stated reliability repairs a poor first view": rule(lambda e: e["number_minus_plain"]["poor"][0] >= .05 and e["number_minus_plain"]["poor"][1] > 0),
       "2 no harm after a good first view": rule(lambda e: e["number_minus_plain"]["good"][1] > -.05), "3 as good as weighing outside, poor first view": rule(lambda e: e["number_minus_weighed"]["poor"][1] > -.05),
       "4 words do as well as numbers, poor first view": rule(lambda e: e["words_minus_number"]["poor"][1] > -.05)}
out["rules"] = res; json.dump(out, open("results/second_look/summary_remember.json", "w"), indent=1); print(json.dumps(out, indent=1))
