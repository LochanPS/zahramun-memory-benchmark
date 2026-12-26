"""Applies the rules of PLAN.md to the raw results: python memory_threshold/analyze.py RAW_DIR OUT_DIR"""
import glob, gzip, json, random, sys
from collections import Counter, defaultdict
import numpy as np
from world import *
RAW, OUT = sys.argv[1:3]; T = 20; PS = [.03, .1, .2, .35, .5]; MID = [.1, .2, .35]; HOWS = ["crude", "realistic"]
D, HEAD = {}, {}
for g in glob.glob(f"{RAW}/*.jsonl.gz"):
    L = [json.loads(x) for x in gzip.open(g, "rt")]; k = (g.split("/")[-1].split("_")[0], *L[0]["job"]); D[k], HEAD[k] = L[1:], L[0]
rng = np.random.default_rng(0)

def ci(x):  # bootstrap over facts (rows)
    x = np.asarray(x, float); b = x[rng.integers(0, len(x), (4000, len(x)))].mean(1); return [round(float(v), 3) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))]

# ---------- long runs: survival S[fact, step] ----------
S = {}
for (st, kind, arm, R, how), rows in D.items():
    if kind != "run": continue
    n = 48 if st == "main" else 30
    for p in {x["p"] for x in rows}: S[st, arm, R, how, p] = np.zeros((n, T))
    for x in rows:
        if "s" in x: S[st, arm, R, how, x["p"]][x["i"], x["t"] - 1] = x["s"]
F = facts(48, 111)                                          # no-model arms, on the same facts and the same accidents
for how in HOWS:
    for R in (1, 3, 5, 9):
        for p in PS:
            for arm in ("none", "vote"):
                Z = np.zeros((48, T))
                for i, f in enumerate(F):
                    c = [note(f, f["true"])] * R; tie = random.Random(i)
                    for t in range(1, T + 1):
                        d = random.Random(f"dmg{how}{R}{p}{i}{t}")
                        for k in range(R):
                            u, q = d.random(), random.Random(d.random())
                            if u < p: c[k] = damage(f, c[k], how, q)
                        if arm == "vote":
                            v = plurality(f, c, tie)
                            if v: c = [note(f, v)] * R
                        Z[i, t - 1] = alive(f, c)
                S["main", arm, R, how, p] = Z
life = {k: v.mean(1) for k, v in S.items()}                 # per fact: average survival over steps 1-20

# ---------- single repairs ----------
def state(f, vals):
    w = Counter(v for v in vals if v is not None and v != f["true"]); return (sum(v == f["true"] for v in vals), max(w.values(), default=0))
def coded(x):
    """Outputs of one input, as: T true, N none, W commonest wrong input value, O another wrong input value, Xk a new value."""
    f = x["f"]; w = Counter(v for v in x["inp"] if v is not None and v != f["true"]).most_common(); new = {}
    m = {f["true"]: "T", None: "N", **{v: "O" for v, _ in w}, **({w[0][0]: "W"} if w else {})}
    return [m[v] if v in m else "X%d" % new.setdefault(v, len(new)) for v in x["out"]]
CAL = {}
for (st, kind, arm, R, how), rows in D.items():
    if kind == "cal":
        tab = defaultdict(list)
        for x in rows: tab[state(x["f"], x["inp"])].append(coded(x))
        CAL[st, arm, R, how] = tab
def near(tab, s, memo={}):
    k = (id(tab), s)
    if k not in memo:
        got = []
        for q in sorted(tab, key=lambda q: (abs(q[0] - s[0]) * 1.5 + abs(q[1] - s[1]), q)):
            got += tab[q]
            if len(got) >= 8: break
        memo[k] = got
    return memo[k]

def scalars(tab, R):
    """The two numbers of the toy in docs/MEMORY_THRESHOLD.md: e = error of a repair when a plain vote would be right; c = share repeated by a second repair."""
    e, both, n = [], 0, 0
    for (r, s), L in tab.items():
        if r > s:
            for o in L:
                e += [v != "T" for v in o]
                for a in range(len(o)):
                    for b in range(len(o)):
                        if a != b and o[a] != "T": n += 1; both += o[a] == o[b]
    return float(np.mean(e)), both / n if n else 0.

def predict(st, arm, R, how, p, mode, M=1500):
    r = random.Random(f"{arm}{R}{how}{p}{mode}"); tab = CAL[st, "indep" if arm == "one" else arm, R, how]; e, c = scalars(tab, R); out = np.zeros(T); new = 10
    for _ in range(M):
        X = [0] * R                                          # 0 true, 1 stale, -1 none, 10+ other wrong values
        for t in range(T):
            for k in range(R):
                if r.random() < p: new += 1; X[k] = new if how == "crude" else r.choice((1, -1))
            if 0 not in X: break
            w = [v for v, _ in Counter(v for v in X if v > 0).most_common()]; s = (X.count(0), X.count(w[0]) if w else 0)
            if mode == "toy":                                # vote, then errors that are shared (c) or not (1-c)
                cnt = Counter(v for v in X if v >= 0); top = max(cnt.values()); m = r.choice([v for v in cnt if cnt[v] == top])
                new += 1; bad = w[0] if w and w[0] != m else new
                if arm == "one": X = [bad if r.random() < e else m] * R
                elif r.random() < e * c: X = [bad] * R
                else:
                    X = [m] * R
                    for k in range(R):
                        if r.random() < e * (1 - c): new += 1; X[k] = new
            else:                                            # look up measured single repairs of memories in the same state
                L = near(tab, s); o = r.choice(L); new += 10
                codes = [r.choice(o)] * R if arm == "one" else r.sample(o, R) if mode == "joint" else [r.choice(r.choice(L)) for _ in range(R)]
                Y = []
                for k, v in enumerate(codes):
                    if v[0] == "X" and mode != "joint" and arm != "one": Y.append(new + 20 + k)
                    else: Y.append(0 if v == "T" else -1 if v == "N" else (w[0] if w else new) if v == "W" else (r.choice(w[1:]) if len(w) > 1 else new) if v == "O" else new + 1 + int(v[1:]))
                X = Y; new += 40
            cnt = Counter(v for v in X if v >= 0); top = max(cnt.values(), default=0)
            if cnt.get(0, 0) == top and top: out[t] += 1 / sum(v == top for v in cnt.values())
            if 0 not in X: break
    return out / M

def same(rows):
    """Damaged inputs where a plain vote is right: how often two repairs state the same wrong value, against chance."""
    G = [(state(x["f"], x["inp"]), x) for x in rows]; G = [(s, x) for s, x in G if s[0] > s[1] and s[0] < len(x["inp"])]
    a = np.array([[v is not None and v != x["f"]["true"] for v in x["out"]] for _, x in G], float); wrong = a.mean(1)
    n = a.shape[1]; obs = np.array([sum(p != q and x["out"][p] == x["out"][q] and a[i, p] for p in range(n) for q in range(n)) / (n * (n - 1)) for i, (_, x) in enumerate(G)])
    m = np.array([max(1, len({v for v in x["inp"] if v is not None and v != x["f"]["true"]})) for _, x in G]); ss = np.array([str(s) for s, _ in G])
    def go(ix):
        w, s = wrong[ix], ss[ix]; e = {q: w[s == q].mean() for q in set(s)}; ch = np.mean([e[q] ** 2 for q in s] / m[ix]); return obs[ix].mean(), ch
    B = [go(rng.integers(0, len(G), len(G))) for _ in range(1000)]; o, ch = go(np.arange(len(G))); rat = [x / y for x, y in B if y > 0]
    return dict(inputs=len(G), wrong_value=round(float(wrong.mean()), 3), no_or_two_values=round(float(np.mean([[v is None for v in x["out"]] for _, x in G])), 3), same_wrong=round(float(o), 4), chance=round(float(ch), 4), ratio=round(float(o / ch), 2) if ch else None, ratio_ci=[round(float(v), 2) for v in np.percentile(rat, [2.5, 97.5])] if rat else None,
                given_wrong_second_same=round(float(o / wrong.mean()), 3) if wrong.mean() else None, even_guess=round(float(np.mean(1 / m)), 3))

if __name__ == "__main__":
    res = dict(life={"|".join(map(str, k)): ci(v) for k, v in sorted(life.items(), key=str)}, curves={"|".join(map(str, k)): [round(float(x), 3) for x in v.mean(0)] for k, v in S.items()})
    res["claim1"] = {}
    for st, arm in (("main", "one"), ("main", "vote"), ("strong", "one")):
        for how in HOWS: res["claim1"][f"{st} {arm} {how} (9 copies minus 3)"] = {p: ci(life[st, arm, 9, how, p] - life[st, arm, 3, how, p]) for p in PS if (st, arm, 9, how, p) in life}
    res["single"] = {f"{k[0]} {k[2]} R={k[3]} {k[4]}": same(v) for k, v in sorted(D.items(), key=str) if k[1] == "cal" and k[3] > 1}
    res["scalars"] = {f"{k[0]} {k[1]} R={k[2]} {k[3]}": [round(x, 3) for x in scalars(v, k[2])] for k, v in CAL.items()}
    P = []
    for k in sorted(S, key=str):
        st, arm, R, how, p = k
        if arm in ("none", "vote") or (st, "indep" if arm == "one" else arm, R, how) not in CAL: continue
        q = {m: predict(*k, m) for m in ("joint", "independent", "toy")}
        P.append(dict(cell=k, seen=round(float(life[k].mean()), 3), end=round(float(S[k][:, -1].mean()), 3), **{m: round(float(v.mean()), 3) for m, v in q.items()}, joint_end=round(float(q["joint"][-1]), 3)))
    res["predictions"] = P
    def err(m, sel): x = [abs(a[m] - a["seen"]) for a in P if sel(a)]; return round(float(np.mean(x)), 3) if x else None
    sets = {"all main cells": lambda a: a["cell"][0] == "main", "one": lambda a: a["cell"][:2] == ("main", "one"), "per-copy arms": lambda a: a["cell"][0] == "main" and a["cell"][1] != "one", "strong": lambda a: a["cell"][0] == "strong"}
    res["prediction_error"] = {n: {m: err(m, s) for m in ("joint", "independent", "toy")} for n, s in sets.items()}
    A = np.array([[a["seen"], a["joint"], a["independent"]] for a in P if sets["per-copy arms"](a)]); 
    res["claim2b_gain_per_copy_cells (independent error minus joint error)"] = ci(abs(A[:, 2] - A[:, 0]) - abs(A[:, 1] - A[:, 0])) if len(A) else None
    def diff(a, b, ps=MID, Ra=5, Rb=5):                      # over every damage kind and p where both ways were run
        c = [(h, p) for h in HOWS for p in ps if ("main", a, Ra, h, p) in life and ("main", b, Rb, h, p) in life]
        return ci(np.mean([life["main", a, Ra, h, p] - life["main", b, Rb, h, p] for h, p in c], 0)) + [f"{len(c)} cells"]
    try:
        res["claim3"] = {"varied - indep": diff("varied", "indep"), "mixed - indep": diff("mixed", "indep"), "mixed - varied": diff("mixed", "varied"),
            "p=.2: mixed - main model alone (varied)": diff("mixed", "varied", [.2]), "p=.2: mixed - second model alone": diff("mixed", "second", [.2]), "p=.2: second model alone - indep": diff("second", "indep", [.2])}
        res["claim4"] = {"per-copy repair, 3 copies - one repair, 9 copies (same notes read)": diff("indep", "one", MID, 3, 9), "per-copy 5 - one repair 5": diff("indep", "one"),
            **{f"vote 5 - {a} 5": diff("vote", a) for a in ("one", "indep", "varied", "mixed")}, **{f"{a} 5 - no repair 5": diff(a, "none") for a in ("one", "indep", "varied", "mixed")}}
        L = D["main", "log", "log", 0, "none"]; res["log_safe"] = ci([np.mean(x["ok"]) for x in L if x["kind"] == "safe"])
        res["log_hurt"] = {f"{h} R={R} p={p} t={t}": [round(float(np.mean([x[c] for x in L if x["kind"] == "hurt" and (x["how"], x["R"], x["p"], x["t"]) == (h, R, p, t)])), 3) for c in ("ok", "code")] for h in HOWS for R in (3, 5, 9) for p in PS for t in (5, 10, 20)}
    except KeyError as x: print("missing", x)
    res["cost"] = {"|".join(map(str, k)): dict(secs=h["secs"], use=h["use"]) for k, h in sorted(HEAD.items(), key=str)}
    json.dump(res, open(f"{OUT}/summary.json", "w"), indent=1)
    for k in ("claim1", "single", "scalars", "prediction_error", "claim2b_gain_per_copy_cells (independent error minus joint error)", "claim3", "claim4", "log_safe"):
        v = res.get(k); print("\n==", k); print("\n".join(f"  {a}: {b}" for a, b in v.items()) if isinstance(v, dict) else v)
    for a in P: print(a)
