"""Applies the rules in PLAN5.md. python second_look/analyze_dial.py"""
import glob, json, os, re
import numpy as np
rng = np.random.default_rng(0); QS = ("poor", "good"); PS = (25, 60, 95); out = {}
def temper(m, OLD="results/second_look"):
    """One temperature per model, from its no-note answers on the stage 4 sites."""
    L, y = [], []
    for f in glob.glob(f"{OLD}/when/{m}.jsonl") + glob.glob(f"{OLD}/when_b/{m}.jsonl"):
        for r in map(json.loads, open(f)):
            for q in QS:
                if "raw" not in r: p = r["none"][q]
                else:
                    a, c = r["answer"][f"none {q}"], re.search(r"Probability:\D*(\d+(?:\.\d+)?)", r["raw"][f"none {q}"], re.I); c = min(max(float(c[1]) / 100 if c else .25, .25), .99)
                    if a is None: continue
                    p = [c if v == a else (1 - c) / 3 for v in r["options"]]
                L.append(np.log(np.clip(p, 1e-6, 1))); y.append(r["options"].index(r["truth"]))
    L = np.array(L); loss = lambda T: -np.mean([(z := l / T)[k] - np.log(np.exp(z).sum()) for l, k in zip(L, y)])
    return float(min(np.geomspace(.3, 30, 100), key=loss)), len(L)
r3 = lambda v: [round(float(x), 3) for x in v]
for f in sorted(glob.glob("results/second_look/dial/*.jsonl")):
    m = os.path.basename(f)[:-6]; T, seen = temper(m); R = [json.loads(l) for l in open(f)]; n = len(R); ix = rng.integers(0, n, (10000, n)); ci = lambda x: r3((x.mean(), *np.percentile(x[ix].mean(1), [2.5, 97.5])))
    def got(r, a): return .25 if a is None else float(a == r["truth"])
    def outside(r, q, p, note, T=T):
        l = np.log(np.clip(r["probs"][f"none {q}"], 1e-6, 1)) / T + np.log([p / 100 if v == note else (1 - p / 100) / 3 for v in r["options"]])
        return None if l.max() - l.min() < 1e-9 else r["options"][int(np.argmax(l))]
    way = {"read": lambda r, q, p, k, note: r["answer"][f"{k} {p} {q}"], "outside": lambda r, q, p, k, note: outside(r, q, p, note), "outside_raw": lambda r, q, p, k, note: outside(r, q, p, note, 1),
           "switch": lambda r, q, p, k, note: note if p > 50 else r["answer"][f"none {q}"], "picture": lambda r, q, p, k, note: r["answer"][f"none {q}"]}
    S = {w: {(p, q): np.array([p / 100 * got(r, g(r, q, p, "right", r["truth"])) + (1 - p / 100) * got(r, g(r, q, p, "wrong", r["wrong"])) for r in R]) for p in PS for q in QS} for w, g in way.items()}
    A = {w: np.mean(list(s.values()), 0) for w, s in S.items()}
    def follow(p, qs=QS, ks=("right", "wrong")):
        """Share of cases where the note is the answer although the picture alone gives another answer."""
        c = np.array([[r["answer"][f"none {q}"] != (r["truth"] if k == "right" else r["wrong"]) for q in qs for k in ks] for r in R], float); t = np.array([[r["answer"][f"{k} {p} {q}"] == (r["truth"] if k == "right" else r["wrong"]) for q in qs for k in ks] for r in R], float) * c
        c, t = c.sum(1), t.sum(1); return dict(cases=int(c.sum()), share=r3((t.sum() / c.sum(), *np.percentile(t[ix].sum(1) / np.maximum(c[ix].sum(1), 1), [2.5, 97.5]))))
    out[m] = dict(sites=n, temperature=round(T, 2), fitted_on=seen, accuracy={w: round(float(a.mean()), 3) for w, a in A.items()}, by_reliability={w: {str(p): round(float(np.mean([s[p, q].mean() for q in QS])), 3) for p in PS} for w, s in S.items()},
        outside_minus={w: ci(A["outside"] - A[w]) for w in ("read", "switch", "picture", "outside_raw")}, follows_note_against_picture={**{str(p): follow(p) for p in PS}, **{f"{p} {q}": follow(p, (q,)) for p in PS for q in QS}}, no_answer=sum(a is None for r in R for a in r["answer"].values()))
M = list(out); g = lambda v: dict(per_model=v, general=len(v) == 3 and all(v.values()))
out["rules"] = {"1 worthless notes are still followed": g({m: out[m]["follows_note_against_picture"]["25"]["share"][1] > .5 for m in M}),
    "2 weighing outside beats reading": g({m: out[m]["outside_minus"]["read"][0] >= .05 and out[m]["outside_minus"]["read"][1] > 0 for m in M}), "3 weighing, not just switching": g({m: out[m]["outside_minus"]["switch"][1] > 0 for m in M})}
json.dump(out, open("results/second_look/summary_dial.json", "w"), indent=1); print(json.dumps(out, indent=1))
