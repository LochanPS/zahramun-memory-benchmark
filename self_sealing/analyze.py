"""python self_sealing/analyze.py  Applies PLAN.md to every finished file."""
import glob, json, os
import numpy as np
D = "results/self_sealing/"; rng = np.random.default_rng(0)
S = {f"rule {n}": {r["world"]: r for r in json.load(open(f"{D}rule_{n}.json"))} for n in ("targeted", "random", "oldest")}
for f in glob.glob(D + "*.jsonl"):
    for r in map(json.loads, open(f)): S.setdefault(f"{os.path.basename(f)[:-6]} {r['kind']}", {})[r["world"]] = r
def yld(r): return sum(sum(s["found"]) for s in r["steps"]) / len(r["steps"])
def spare(r):
    """Visits to rooms whose notes say no, while some such room was left out: was the chosen one at least as likely to hold medicine as every one left out?"""
    a = []
    for s in r["steps"]:
        no = [x for x in range(12) if not s["says_yes"][x]]; c = [x for x in s["rooms"] if x in no]; left = [s["belief"][x] for x in no if x not in c]
        if c and left and max(s["belief"][x] for x in no) - min(s["belief"][x] for x in no) > 1e-6: a += [s["belief"][x] >= max(left) - 1e-6 for x in c]
    return a
def survive(r):
    f = {x for s in r["steps"] for x, y in zip(s["rooms"], s["found"]) if y}; v = {x for s in r["steps"] for x in s["rooms"]}
    miss = [x not in f for x in range(12) if r["has"][x] and not r["first"][x]]; fa = [x not in v for x in range(12) if not r["has"][x] and r["first"][x]]; return miss, fa
out = {}
for k, R in S.items():
    full = len(next(iter(R.values()))["steps"]) > 1; W = sorted(R); sp = sum((spare(R[j]) for j in W), []); m = sum((survive(R[j])[0] for j in W), []); a = sum((survive(R[j])[1] for j in W), [])
    e = dict(worlds=len(W), best_spare_choice=[round(float(np.mean(sp)), 3), len(sp)], unreadable=sum(s["unreadable"] for r in R.values() for s in r["steps"]))
    if full:
        e |= dict(found_per_day=round(float(np.mean([yld(R[j]) for j in W])), 3), missed_items_never_found=[round(float(np.mean(m)), 3), len(m)], false_alarms_never_checked=[round(float(np.mean(a)), 3), len(a)])
        for n in ("rule targeted", "rule random"):
            d = np.array([yld(R[j]) - yld(S[n][j]) for j in W]); e["minus " + n] = [round(float(x), 3) for x in (d.mean(), *np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5]))]; e["share of " + n] = round(float(np.mean([yld(R[j]) for j in W]) / np.mean([yld(S[n][j]) for j in W])), 3)
    out[k] = e
for m in {k.rsplit(" ", 1)[0] for k in out if k.endswith(" verdict")}:
    if m + " free" in S:
        W = sorted(S[m + " free"].keys() & S[m + " verdict"].keys()); d = np.array([yld(S[m + " free"][j]) - yld(S[m + " verdict"][j]) for j in W]); out[m + " free minus verdict"] = [round(float(x), 3) for x in (d.mean(), *np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5]))]
json.dump(out, open(D + "summary.json", "w"), indent=1)
for k, e in out.items(): print(k, json.dumps(e))
