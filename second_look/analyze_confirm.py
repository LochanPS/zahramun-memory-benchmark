"""Applies the rules in PLAN6.md. python second_look/analyze_confirm.py"""
import glob, json, os
import numpy as np
from collections import Counter
rng = np.random.default_rng(0); TEMP = json.load(open("second_look/temps.json")); out = {}
r3 = lambda v: [round(float(x), 3) for x in v]
def add(P, w): return sum(np.log(np.clip(p, 1e-6, 1)) / t for p, t in zip(P, w))
for f in sorted(glob.glob("results/second_look/confirm/*.jsonl")):
    m = os.path.basename(f)[:-6]; R = [json.loads(l) for l in open(f)]; n = len(R); ix = rng.integers(0, n, (10000, n)); QS = list(R[0]["none"]); T = TEMP[m.replace("fake-", "")]
    ci = lambda x: r3((x.mean(), *np.percentile(x[ix].mean(1), [2.5, 97.5])))
    got = lambda r, a: .25 if a is None else float(a == r["truth"])
    top = lambda r, l: None if max(l) - min(l) < 1e-9 else r["options"][int(np.argmax(l))]
    def vote(r, q):
        """Most named answer; ties go to the newest of the tied."""
        a = [v["a"] for v in [r["none"][q]] + r["blind"] if v["a"]]; c = Counter(a); return max(reversed(a), key=lambda v: c[v]) if a else None
    P = lambda r, q: [r["none"][q]["p"]] + [b["p"] for b in r["blind"]]
    way = {"first": lambda r, q: r["none"][q]["a"], "read": lambda r, q: r["plain"][q][-1]["a"], "last": lambda r, q: r["blind"][-1]["a"], "vote": vote,
           "equal": lambda r, q: top(r, add(P(r, q), [1] * 5)), "weighed": lambda r, q: top(r, add(P(r, q), [T[k] for k in [q] + r["later"]]))}
    S = {w: {q: np.array([got(r, g(r, q)) for r in R]) for q in QS} for w, g in way.items()}; A = {w: np.mean(list(s.values()), 0) for w, s in S.items()}
    e = dict(sites=n, temperatures=T, accuracy={w: round(float(a.mean()), 3) for w, a in A.items()}, by_first_view={q: {w: round(float(S[w][q].mean()), 3) for w in way} for q in QS},
        weighed_minus={w: ci(A["weighed"] - A[w]) for w in way if w != "weighed"}, weighed_minus_read_by_first_view={q: ci(S["weighed"][q] - S["read"][q]) for q in QS}, no_answer=sum(v["a"] is None for r in R for v in [*r["none"].values(), *r["blind"], *sum(r["plain"].values(), [])]))
    if R[0]["dial"]:
        K = [(k, q) for k in ("right", "wrong") for q in ("poor", "good")]; note = lambda r, k: r["truth"] if k == "right" else r["wrong"]; c = np.array([[r["none"][q]["a"] != note(r, k) for k, q in K] for r in R], float); d = c.sum(1)
        t = {p: (c * np.array([[r["dial"][f"{k} {p} {q}"]["a"] == note(r, k) for k, q in K] for r in R])).sum(1) for p in (25, 60, 95)}; sh = {p: (v.sum() / d.sum(), v[ix].sum(1) / d[ix].sum(1)) for p, v in t.items()}
        ival = lambda a, b: r3((a, *np.percentile(b, [2.5, 97.5]))); e["follows_note_against_picture"] = {str(p): ival(*v) for p, v in sh.items()}; e["effect_of_stated_reliability"] = ival(sh[95][0] - sh[25][0], sh[95][1] - sh[25][1])
    out[m] = e
M = [m for m in out]; small = [m for m in M if "effect_of_stated_reliability" in out[m]]
def rule(t, ms): v = {m: bool(t(out[m])) for m in ms}; return dict(per_model=v, both_small_models=len(small) == 2 and all(v[m] for m in small), all_three=len(v) == 3 and all(v.values()))
res = {"1 weighed beats reading": rule(lambda e: e["weighed_minus"]["read"][0] >= .05 and e["weighed_minus"]["read"][1] > 0, M), "2 does no harm after a good first view": rule(lambda e: e["weighed_minus_read_by_first_view"]["good"][1] > -.05, M),
       "3 beats a plain vote": rule(lambda e: e["weighed_minus"]["vote"][1] > 0, M), "4 beats the newest look": rule(lambda e: e["weighed_minus"]["last"][1] > 0, M), "5 stated reliability is ignored": rule(lambda e: e["follows_note_against_picture"]["25"][1] > .5 and e["effect_of_stated_reliability"][2] < .10, small)}
out["rules"] = res; json.dump(out, open("results/second_look/summary_confirm.json", "w"), indent=1); print(json.dumps(out, indent=1))
