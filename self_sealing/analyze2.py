"""Applies PLAN2.md. python self_sealing/analyze2.py"""
import glob, json, os
import numpy as np
D = "results/self_sealing/"; rng = np.random.default_rng(0); T = {r["world"]: r for r in json.load(open(D + "rule_targeted.json"))}; out = {}
yld = lambda r: sum(sum(s["found"]) for s in r["steps"]) / len(r["steps"])
def ci(x): x = np.asarray(x); return [round(float(v), 3) for v in (x.mean(), *np.percentile(x[rng.integers(0, len(x), (10000, len(x)))].mean(1), [2.5, 97.5]))]
for f in sorted(glob.glob(D + "plan2/*.jsonl")):
    R = {(r["kind"], r["world"]): r for r in map(json.loads, open(f))}; m = os.path.basename(f)[:-6]
    if len(R) < 120: print(m, len(R), "of 120 runs: not scored until complete"); continue
    Y = {k: np.array([yld(R[k, j]) for j in range(40, 80)]) for k in ("verdict", "tagged", "log")}; t = np.array([yld(T[j]) for j in range(40, 80)])
    d = {f"{a}_minus_{b}": ci(Y[a] - Y[b]) for a, b in (("tagged", "verdict"), ("tagged", "log"), ("log", "verdict"))}
    out[m] = dict(found_per_day={k: round(float(v.mean()), 3) for k, v in Y.items()}, targeted_rule=round(float(t.mean()), 3), share_of_targeted={k: round(float(v.mean() / t.mean()), 3) for k, v in Y.items()}, **d, unreadable=sum(s["unreadable"] for r in R.values() for s in r["steps"]),
                  rules={"1 the label helps": d["tagged_minus_verdict"][0] >= .10 and d["tagged_minus_verdict"][1] > 0, "2 better than history without it": d["tagged_minus_log"][1] > 0})
if out: json.dump(out, open(D + "summary_plan2.json", "w"), indent=1); print(json.dumps(out, indent=1))
