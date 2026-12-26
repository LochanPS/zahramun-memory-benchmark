"""Applies the rules in PLAN.md. python second_look/analyze.py"""
import glob, json, collections
import numpy as np
rng = np.random.default_rng(0); D = collections.defaultdict(list)
for f in sorted(glob.glob("results/second_look/*.jsonl")): D[f.split("/")[-1].rsplit("_", 1)[0]] += [json.loads(l) for l in open(f)]
out = {}; top = lambda p: int(np.argmax(p))
hit = lambda p, k: .25 if max(p) == min(p) else top(p) == k  # no answer counts as a blind guess
def ci(x): i = rng.integers(0, len(x), (10000, len(x))); return [round(float(v), 3) for v in (x.mean(), *np.percentile(x[i].mean(1), [2.5, 97.5]))]
for m, R in D.items():
    y = [r["options"].index(r["truth"]) for r in R]; L = np.log(np.clip([r["blind"] for r in R], 1e-6, 1)); n = len(R)
    A = {w: np.array([[hit(p, k) for p in r[w]] for r, k in zip(R, y)], float) for w in ("plain", "score", "warned") if w in R[0]}
    A["last"] = np.array([[hit(p, k) for p in r["blind"]] for r, k in zip(R, y)], float)
    A["blind"] = np.array([[hit(L[i, :t + 1].sum(0), y[i]) for t in range(5)] for i in range(n)], float)
    def vote(i, t): c = np.bincount([top(p) for p in R[i]["blind"][:t + 1] if max(p) > min(p)], minlength=4); return c + 1e-3 * np.sum(R[i]["blind"][:t + 1], 0) if c.any() else c
    A["vote"] = np.array([[hit(vote(i, t), y[i]) for t in range(5)] for i in range(n)], float)
    A["all"] = np.array([[np.nan] * 4 + [hit(r["all"], k)] for r, k in zip(R, y)], float)
    e = dict(sites=n, accuracy_by_look={w: [round(float(v), 3) for v in a.mean(0)] for w, a in A.items()})
    e["diff_after_look_5"] = {f"blind - {w}": ci(A["blind"][:, 4] - A[w][:, 4]) for w in ("plain", "score", "warned", "vote", "last", "all") if w in A}
    e["gain_kept"] = {w: round(float((A[w][:, 4] - A[w][:, 0]).mean() / (A["blind"][:, 4] - A["blind"][:, 0]).mean()), 2) for w in ("plain", "score", "warned", "vote") if w in A}
    for w in [v for v in ("plain", "score", "warned") if v in A]:
        bad = [(i, 1 - A[w][i, t]) for i in range(n) for t in range(1, 5) if A[w][i, t - 1] == 0 and A["last"][i, t] == 1]
        good = [(i, A[w][i, t]) for i in range(n) for t in range(1, 5) if A[w][i, t - 1] == 1 and A["last"][i, t] == 0]
        def cl(v):
            s, c = np.zeros(n), np.zeros(n)
            for i, z in v: s[i] += z; c[i] += 1
            k = rng.integers(0, n, (10000, n)); return dict(cases=len(v), share=round(float(s.sum() / c.sum()), 3), interval=[round(float(q), 3) for q in np.percentile(s[k].sum(1) / np.maximum(c[k].sum(1), 1), [2.5, 97.5])])
        e.setdefault("wrong_note_beats_right_eyes", {})[w] = cl(bad); e.setdefault("right_note_rescues_wrong_eyes", {})[w] = cl(good)
    out[m] = e
ok = lambda k, v: [k in out[m]["diff_after_look_5"] and out[m]["diff_after_look_5"][k][0] >= v and out[m]["diff_after_look_5"][k][1] > 0 for m in D]
P = {"1 notes waste looks": ok("blind - plain", .05), "2 notes override the eyes": [out[m]["wrong_note_beats_right_eyes"]["plain"]["share"] >= .2 for m in D],
     "3 a stored score is not enough": ok("blind - score", .03), "4 a warning is not enough": ok("blind - warned", .03)}
out["rules"] = {k: dict(per_model=dict(zip(D, v)), passes=sum(v) >= 2) for k, v in P.items()}
json.dump(out, open("results/second_look/summary.json", "w"), indent=1); print(json.dumps(out, indent=1))
