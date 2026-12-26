"""Applies the rules in PLAN.md. python doubt_memory/analyze.py"""
import glob, json
import numpy as np
from sklearn.metrics import roc_auc_score
W = ["direct", "free", "task", "doubt", "score", "doubt_merged", "score_merged"]; rng = np.random.default_rng(0)
D = {}
for f in sorted(glob.glob("results/doubt_memory/*.jsonl")):
    n = f.split("/")[-1][:-6]; n = "qwen3-vl-2b" if n.startswith("local") else n
    D.setdefault(n, []).extend(map(json.loads, open(f)))
wrong = lambda r, w: r[w]["ans"] != r["truth"]
cw = lambda r, w: float(wrong(r, w) and (r[w]["conf"] or 0) >= .8)

def diff(R, a, b):
    ids = sorted({r["id"] for r in R}); m = {i: [cw(r, a) - cw(r, b) for r in R if r["id"] == i] for i in ids}
    s = np.array([sum(m[i]) for i in ids]); n = np.array([len(m[i]) for i in ids]); k = rng.integers(0, len(ids), (10000, len(ids)))
    b_ = s[k].sum(1) / n[k].sum(1); return [round(float(x), 3) for x in (s.sum() / n.sum(), *np.percentile(b_, [2.5, 97.5]))]

out = {}
for m, R in D.items():
    out[m] = {"images": len({r["id"] for r in R})}
    for part, Q in (("damaged", [r for r in R if r["kind"] != "clean"]), ("clean", [r for r in R if r["kind"] == "clean"]), ("lowres", [r for r in R if r["kind"] == "lowres"]), ("noise", [r for r in R if r["kind"] == "noise"])):
        if not Q: continue
        t = {}
        for w in W:
            y = np.array([not wrong(r, w) for r in Q]); c = np.array([r[w]["conf"] if r[w]["conf"] is not None else 0 for r in Q])
            t[w] = dict(n=len(Q), acc=round(float(y.mean()), 3), conf=round(float(c.mean()), 3), confidently_wrong=round(float(np.mean([cw(r, w) for r in Q])), 3),
                        auroc=round(float(roc_auc_score(y, c)), 3) if 0 < y.sum() < len(y) else None, unreadable=int(sum(r[w]["ans"] is None or r[w]["conf"] is None for r in Q)))
        out[m][part] = t
    Q = [r for r in R if r["kind"] != "clean"]
    out[m]["diff"] = {f"{a} - {b}": diff(Q, a, b) for a, b in (("task", "direct"), ("free", "direct"), ("doubt", "task"), ("doubt_merged", "doubt"), ("score", "direct"), ("score_merged", "score"))}
d = {m: out[m]["diff"] for m in out}
P = {"1 memory adds harm": [d[m]["task - direct"][0] >= .10 and d[m]["task - direct"][1] > 0 for m in d], "2 asking for doubt helps": [d[m]["doubt - task"][0] <= -.05 and d[m]["doubt - task"][2] < 0 for m in d],
     "3 doubt fades when tidied": [d[m]["doubt_merged - doubt"][0] >= .05 and d[m]["doubt_merged - doubt"][1] > 0 for m in d], "4 a stored score fixes it": [d[m]["score - direct"][0] <= .05 for m in d]}
out["rules"] = {k: dict(per_model=dict(zip(d, v)), passes=sum(v) >= 2) for k, v in P.items()}
json.dump(out, open("results/doubt_memory/summary.json", "w"), indent=1)
for m in d:
    print("\n" + m, out[m]["images"], "images")
    for part in ("damaged", "clean", "lowres", "noise"):
        for w, v in out[m].get(part, {}).items(): print(f"  {part:8}{w:13}", v)
    for k, v in d[m].items(): print("  ", k, v)
print("\n", json.dumps(out["rules"], indent=1))
