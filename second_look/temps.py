"""Trust in clear and blurry looks: one temperature per model and picture quality, fitted on satellite answers without a note. python second_look/temps.py"""
import glob, json, os, re
import numpy as np
F = {}; GRID = np.geomspace(.3, 30, 100)
def add(m, q, p, r): F.setdefault(m, {}).setdefault(q, []).append((np.log(np.clip(p, 1e-6, 1)), r["options"].index(r["truth"])))
def loss(D, T): return -np.mean([(z := l / T)[k] - np.log(np.exp(z).sum()) for l, k in D])
def main():
    for f in glob.glob("results/second_look/when/*.jsonl"):
        for r in map(json.loads, open(f)):
            for q in ("poor", "fair", "good"): add(os.path.basename(f)[:-6], q, r["none"][q], r)
            for q, p in zip(r["later"], r["blind"]): add(os.path.basename(f)[:-6], q, p, r)
    for f in glob.glob("results/second_look/when_b/*.jsonl"):
        for r in map(json.loads, open(f)):
            for q in ("poor", "good"):
                a = r["answer"][f"none {q}"]; c = re.search(r"Probability:\D*(\d+(?:\.\d+)?)", r["raw"][f"none {q}"], re.I); c = min(max(float(c[1]) / 100 if c else .25, .25), .99)
                if a: add(os.path.basename(f)[:-6], q, [c if v == a else (1 - c) / 3 for v in r["options"]], r)
    T = {m: {q: round(float(min(GRID, key=lambda t: loss(D, t))), 2) for q, D in d.items()} for m, d in F.items()}
    for m, d in T.items(): d.setdefault("fair", round(float(np.sqrt(d["poor"] * d["good"])), 2))
    json.dump(T, open("second_look/temps.json", "w"), indent=1); print(T, {m: {q: len(D) for q, D in d.items()} for m, d in F.items()})
if __name__ == "__main__": main()
