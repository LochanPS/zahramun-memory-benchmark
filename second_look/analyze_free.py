"""Applies the rules in PLAN3.md. python second_look/analyze_free.py"""
import collections, glob, json, os
import numpy as np
rng = np.random.default_rng(0); D = collections.defaultdict(list)
for f in sorted(glob.glob("results/second_look/free/*.jsonl")): D[os.path.basename(f).rsplit("_", 1)[0]] += [json.loads(l) for l in open(f)]
def ci(x): i = rng.integers(0, len(x), (10000, len(x))); return [round(float(v), 3) for v in (x.mean(), *np.percentile(x[i].mean(1), [2.5, 97.5]))]
out = {}
for m, R in D.items():
    A = {w: np.array([.25 if max(p) == min(p) else r["options"][int(np.argmax(p))] == r["truth"] for r in R for p in [r["answers"][w]]], float) for w in R[0]["answers"]}
    out[m] = dict(sites=len(R), accuracy={w: round(float(a.mean()), 3) for w, a in A.items()}, separate_minus={w: ci(A["separate"] - A[w]) for w in A if w != "separate"}, merged_minus_running=ci(A["merged"] - A["running"]))
small = [m for m in D if "gemma" not in m]
def rule(w, least): return {m: out[m]["separate_minus"][w][0] >= least and out[m]["separate_minus"][w][1] > 0 for m in D}
P = {"1 survives free notes": rule("running", .05), "2 asking for care is not enough": rule("careful", .03), "3 memory is worth having": rule("last", 0)}
out["rules"] = {k: dict(per_model=v, passes=len(small) == 2 and all(v[m] for m in small)) for k, v in P.items()}
json.dump(out, open("results/second_look/summary_free.json", "w"), indent=1); print(json.dumps(out, indent=1))
