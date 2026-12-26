#!/usr/bin/env python3
"""Decision-risk check, vision (docs/RESEARCH_PLAN.md, Amendment 5). Set up on clean images only.
risk = (1-u) * (1 - own probability) + u * (1 - mean probability of the same label on rebuilt images).
Rebuilt images keep the 8, 16, 32 or 64 main patterns of clean 8x8 patches.
  python scripts/decision_risk_vision.py 0   (seeds 0, 1, 2; needs saves/damage_aware), then: ... report"""
import json, sys
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "notebooks"))
import colab_damage_aware as C  # noqa: E402
D = C.D; OUT = R / "results/decision_risk"; OUT.mkdir(parents=True, exist_ok=True); RANKS = (8, 16, 32, 64)
METHODS = ("raw", "LINK", "LINK4", "u only", "rebuilt only", "RISK")


class Rebuild:
    """Overlapping 8x8 patches (stride 4) projected on the main patterns of clean patches, then averaged."""
    def __init__(s, X, seed=0):
        r = np.random.RandomState(seed); P = F.unfold(torch.from_numpy(X[r.permutation(len(X))[:1500]].transpose(0, 3, 1, 2).copy()), 8, stride=8)
        P = P.transpose(1, 2).reshape(-1, 192); P = P[torch.from_numpy(r.permutation(len(P))[:60000])]
        s.mu = P.mean(0); s.V = torch.linalg.eigh(torch.cov((P - s.mu).T))[1].flip(1)

    def __call__(s, X, k):
        o = []
        for i in range(0, len(X), 256):
            x = torch.from_numpy(X[i:i + 256].transpose(0, 3, 1, 2).copy()); h = x.shape[-1]
            P = F.unfold(x, 8, stride=4).transpose(1, 2) - s.mu; V = s.V[:, :k]; Q = (P @ V @ V.T + s.mu).transpose(1, 2)
            o.append((F.fold(Q, h, 8, stride=4) / F.fold(torch.ones_like(Q), h, 8, stride=4)).clamp(0, 1).numpy().transpose(0, 2, 3, 1))
        return np.concatenate(o)


def run(seed):
    cfg = D.DATASETS["eurosat"]; dd = R / "data/eurosat"; nc = len(cfg["classes"]); f = lambda u: (u / 255.).astype(np.float32)
    Xu, Y = D.load_split_ds("train", dd, cfg); Xe, Ye = D.load_split_ds("test", dd, cfg)
    p = np.random.RandomState(12345).permutation(len(Xu)); nv = int(.1 * len(Xu)); v, t = p[:nv], p[nv:]; h = nv // 2  # same split as the main script
    Xv, Xt, Yt = f(Xu[v]), f(Xu[t]), Y[t]; flat = Xt.reshape(-1, 3); mu, sd = flat.mean(0, dtype=np.float64), flat.std(0, dtype=np.float64) + 1e-6
    stats = [torch.tensor(q, dtype=torch.float32).view(1, 3, 1, 1) for q in (mu, sd)]; Xt, Yt = Xt[:10000], Yt[:10000]
    m = D.build_resnet(nc); m.load_state_dict(torch.load(R / f"saves/damage_aware/eurosat_scratch_clean_s{seed}.pt", map_location="cpu")); m.eval()
    fw = lambda X: C.forward(m, X, "scratch", stats); ref = np.random.RandomState(seed).choice(len(Xt), 6000, replace=False); B = Rebuild(Xt)
    dn = C.Density(fw(Xt[ref])[1], Yt[ref], nc); enc = lambda X: (lambda L, Fs: (L, *dn.fit(Fs, L.argmax(1))))(*fw(X)); V = enc(Xv); Vf = [q[:h] for q in V]
    link, link4 = C.weakest_link(Vf), C.weakest_link(Vf, a=4.)
    def worst(E):  # LINK's worst layer percentile, without the confidence term
        L, O, _ = E; g = [C.pctl(-Vf[1][:, k], -O[:, k]) for k in range(O.shape[1])]; c = L.argmax(1); cv = Vf[0].argmax(1); o = []
        for k in range(O.shape[1]):
            z = g[k].copy()
            for q in np.unique(c):
                j = cv == q; w = j.sum() / (j.sum() + 20)
                if j.any(): z[c == q] = w * C.pctl(-Vf[1][j, k], -O[c == q, k]) + (1 - w) * g[k][c == q]
            o.append(z)
        return np.min(o, 0)
    wf = np.sort(worst(Vf))
    def conf(X, E):
        L = E[0]; c = L.argmax(1); i = np.arange(len(c)); own = 1 - D.softmax(L)[i, c]
        u = (1 - np.searchsorted(wf, worst(E), side="right") / len(wf)) ** 4  # share of clean images that look more normal, 4th power
        alt = 1 - np.mean([D.softmax(fw(B(X, k))[0])[i, c] for k in RANKS], 0)
        J = 1e-7 * np.random.RandomState(0).rand(len(c))
        return dict(zip(METHODS, (1 - own, link(*E), link4(*E), J - u, -alt, -((1 - u) * own + u * alt))))
    thr = {q: np.quantile(s, .2) for q, s in conf(Xv[h:], [q[h:] for q in V]).items()}; res = {}
    for n in ("clean", *D.CORRUPTIONS):
        X, y = (f(Xe), Ye) if n == "clean" else (lambda q, yq: (f(q), yq))(*D.load_corruption(n, dd, cfg)); E = enc(X); ok = E[0].argmax(1) == y
        res[n] = {q: C.score(s, ok, thr[q]) for q, s in conf(X, E).items()}; print(seed, n, {q: round(float(z["silent"]), 3) for q, z in res[n].items()}, flush=True)
    (OUT / f"vision_{seed}.json").write_text(json.dumps(res, default=float)); print("done")


def report():
    S = [json.loads((OUT / f"vision_{s}.json").read_text()) for s in (0, 1, 2)]; N = [n for n in S[0] if n != "clean"]
    print("silent errors, 80% of clean accepted |", N, "| mean | per seed | right kept on clean")
    G = {q: np.array([[r[n][q]["silent"] for n in N] for r in S]) for q in METHODS}; U = {q: np.array([r["clean"][q]["useful"] for r in S]) for q in METHODS}
    for q in METHODS: print(f"{q:13s}", G[q].mean(0).round(3), f"{G[q].mean():.3f}", G[q].mean(1).round(3), f"{U[q].mean():.3f}")
    w = [bool(a < min(b, c)) for a, b, c in zip(G["RISK"].mean(1), G["raw"].mean(1), G["LINK4"].mean(1))]; k = U["RISK"].mean() >= U["raw"].mean() - .02
    print("below raw and LINK4, per seed:", w, "| clean usefulness kept:", bool(k), "-> PASS" if all(w) and k else "-> FAIL")


if __name__ == "__main__":
    torch.set_num_threads(2); report() if sys.argv[1] == "report" else run(int(sys.argv[1]))
