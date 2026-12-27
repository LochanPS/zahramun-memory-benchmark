"""Applies the rules in PLAN8.md. python second_look/analyze_repeat.py"""
import json, sys
import numpy as np
N = 240; m = "gemma-4-26b-a4b-it"; R = [json.loads(l) for l in open(f"results/second_look/repeat/{m}.jsonl")]
if len(R) < N: sys.exit(f"{len(R)} of {N} places: not scored until complete")
rng = np.random.default_rng(0); T = json.load(open("second_look/temps.json"))[m]
def ci(x): x = np.asarray(x, float); i = rng.integers(0, len(x), (10000, len(x))); return [round(float(v), 3) for v in (x.mean(), *np.percentile(x[i].mean(1), [2.5, 97.5]))]
def total(r):
    L = sum(np.log(np.clip(v["p"], 1e-6, 1)) / T[k] for v, k in zip([r["first"]] + r["blind"], ["poor"] + r["later"])); return None if np.ptp(L) < 1e-9 else r["options"][int(np.argmax(L))]
got = lambda r, a: .25 if a is None else float(a == r["truth"])
S = {k: np.array([got(r, r["own"][k][-1]["a"]) for r in R]) for k in ("plain", "words", "neutral")}; S["weighed"] = np.array([got(r, total(r)) for r in R])
S["first"] = np.array([got(r, r["first"]["a"]) for r in R]); S["last"] = np.array([got(r, r["blind"][-1]["a"]) for r in R])
def copies(k):
    c = dict(poor=[0, 0], good=[0, 0])
    for r in R:
        note = r["first"]["a"]
        for t, s in enumerate(r["own"][k]):
            if note and r["blind"][t]["a"] != note: c[s["view"]][0] += s["a"] == note; c[s["view"]][1] += 1
            note = s["a"]
    return {v: [round(a / max(b, 1), 3), b] for v, (a, b) in c.items()}
D = {f"{a}_minus_{b}": ci(S[a] - S[b]) for a, b in (("words", "plain"), ("words", "neutral"), ("neutral", "plain"), ("words", "weighed"), ("weighed", "plain"))}
full = np.array([all(v["a"] for v in [r["first"], *r["blind"], *sum(r["own"].values(), [])]) for r in R])
old = [json.loads(l) for l in open(f"results/second_look/remember/{m}.jsonl")]; e = np.array([got(r, r["own"]["words poor"][-1]["a"]) - got(r, r["own"]["plain poor"][-1]["a"]) for r in old])
out = dict(sites=len(R), accuracy={k: round(float(v.mean()), 3) for k, v in S.items()}, **D, follows_note_against_picture={k: copies(k) for k in ("plain", "words", "neutral")},
           places_without_empty_replies=int(full.sum()), words_minus_plain_there=ci((S["words"] - S["plain"])[full]), words_minus_plain_both_tests=ci(np.concatenate([e, S["words"] - S["plain"]])),
           rules={"1 the label helps": D["words_minus_plain"][0] >= .05 and D["words_minus_plain"][1] > 0, "2 because of what it says": D["words_minus_neutral"][1] > 0, "3 as good as adding looks outside": D["words_minus_weighed"][1] > -.05})
json.dump(out, open("results/second_look/summary_repeat.json", "w"), indent=1); print(json.dumps(out, indent=1))
