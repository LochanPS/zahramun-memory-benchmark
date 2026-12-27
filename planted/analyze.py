"""Applies planted/PLAN.md. python planted/analyze.py [folder]"""
import glob, json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
D = sys.argv[1] if len(sys.argv) > 1 else "results/planted"; out = {}; lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
def crossfit(X, y):
    """Average out-of-fold score over 10 repeats of 5 folds."""
    s = np.zeros(len(y))
    for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0).split(X, y):
        m, d = X[a].mean(0), X[a].std(0) + 1e-9; s[b] += LogisticRegression(max_iter=1000).fit((X[a] - m) / d, y[a]).decision_function((X[b] - m) / d) / 10
    return s
for f in sorted(glob.glob(D + "/test_*.jsonl")):
    m = os.path.basename(f)[5:-6]; R = [json.loads(l) for l in open(f)]; no = [r for r in R if r["yes"] < .5]; y = np.array([r["truth"] for r in no]); n = len(no); rng = np.random.default_rng(0); ix = [i for i in rng.integers(0, n, (4000, n)) if 0 < y[i].sum() < n]
    own = lg(np.array([r["yes"] for r in no])); kinds = sorted({(r["level"], r["kind"]) for r in R}); bad = np.array([[(r["level"], r["kind"]) == k for k in kinds] for r in no], float); miss = np.array([np.mean([p < .5 for p in r["planted"]]) for r in no]); soft = -np.array([lg(np.array(r["planted"])).mean() for r in no])
    s = {"model's own sureness": own, "how bad the view is": crossfit(bad, y), "planted objects missed": miss + 1e-3 * soft, "own + view": crossfit(np.c_[own, bad], y), "own + view + planted": crossfit(np.c_[own, bad, miss, soft], y)}
    auc = lambda a, i=None: roc_auc_score(y if i is None else y[i], a if i is None else a[i]); ci = lambda t: [round(float(v), 3) for v in np.percentile([t(i) for i in ix], [2.5, 97.5])]
    e = dict(queries=len(R), found_when_there={l: round(float(np.mean([r["yes"] >= .5 for r in R if r["truth"] and r["level"] == l])), 3) for l in ("poor", "fair", "good")}, false_yes={l: round(float(np.mean([r["yes"] >= .5 for r in R if not r["truth"] and r["level"] == l])), 3) for l in ("poor", "fair", "good")},
             planted_found={l: round(float(np.mean([p >= .5 for r in no if r["level"] == l for p in r["planted"]])), 3) for l in ("poor", "fair", "good")}, said_no=n, wrongly=int(y.sum()), auc={k: [round(float(auc(v)), 3), *ci(lambda i, v=v: auc(v, i))] for k, v in s.items()})
    g = lambda i=None: auc(s["own + view + planted"], i) - auc(s["own + view"], i); e["gain_from_planting"] = [round(float(g()), 3), *ci(g)]
    e["rules"] = {"1 planting adds to sureness and view quality": bool(e["gain_from_planting"][0] >= .03 and e["gain_from_planting"][1] > 0), "2 planting alone tells something": bool(e["auc"]["planted objects missed"][1] > .5), "3 planted rate matches real rate within .10 at every level": bool(all(abs(e["planted_found"][l] - e["found_when_there"][l]) < .10 for l in e["planted_found"]))}
    out[m] = e
json.dump(out, open(D + "/summary.json", "w"), indent=1); print(json.dumps(out, indent=1))
