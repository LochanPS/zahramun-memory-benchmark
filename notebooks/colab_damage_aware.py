#!/usr/bin/env python3
"""Can a model learn to distrust damaged inputs, including damage it has never seen?

MAIN METHOD: the weakest-link check ("LINK"). It never sees a damaged image.
  1. At several depths of a trained classifier, measure how far the image sits from clean
     training images of the class the classifier names (own shape per class, 64 PCA axes).
  2. Turn each distance into a percentile among clean validation images given that class.
  3. Confidence = the LOWEST of those percentiles and the ordinary confidence percentile.
     One badly fitting layer is enough to reject.
LINK4 is a gentler version: layer percentiles are multiplied by 4 first, so ordinary
confidence decides more often. LEE is the closest published relative (Lee et al. 2018,
arXiv 1807.03888: distance to the nearest class, one shared shape), given the same
lowest-percentile rule so that only the class-specific part differs.

SECOND METHOD (damage-aware head, "DAH"). Take a trained classifier. Damage held-out *labelled
clean* images yourself (cloud patches, blur by down-sampling, lost bands, noise). Fit a
small logistic regression that predicts "is this prediction right?" from (a) the model's
own output and (b) how far the image's internal features sit from clean training data.
Use that probability as the confidence. The classifier itself is not changed.

TEST. One damage family is left out while fitting, then the method is tested on real
corruption files, including the left-out family. `HOLD` below says which files count as
unseen for each left-out family. Other files are reported but not used for the verdict.

PRIMARY METRIC: silent-error rate at 80% clean coverage. Every method picks its own
confidence threshold so that it accepts 80% of clean validation images. We then count, on
damaged images, the share that is accepted AND wrong. Lowering every confidence equally
cannot improve this number, so a method cannot win by refusing everything.

BASELINES: raw softmax; clean temperature (T_clean); temperature fitted on self-damaged
data (T_degr); output-only head (HEAD_out); label-free feature gate (GATE); corruption
training (AUG); ensemble over the seeds (ENS); density-aware calibration after Tomani et
al. 2023, arXiv 2302.05118, in the published form fitted on clean validation data
(DAC_clean) and in a stronger form fitted on the same self-damaged data as ours (DAC_degr).
DAC here is OUR re-implementation; check it against the authors' code before publishing.

DECISION RULE (fixed before the confirmation run; see docs/RESEARCH_PLAN.md).
EuroSAT + scratch was used for development. RESISC45 / ResNet-50 is the confirmation.

RUN (Colab: Runtime > Change runtime type > T4 GPU):
  !git clone -b claude/festive-fermat-rg0ooj https://github.com/LochanPS/zahramun-memory-benchmark
  %cd zahramun-memory-benchmark
  !python notebooks/colab_damage_aware.py --dataset resisc45 --backbone resnet50
Finished models are cached in --ckpt, so an interrupted run continues where it stopped.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "scripts"))
import reliability_common as rc  # noqa: E402
import track_c_depth as D  # noqa: E402
from track_c_vision import AXES, degrade  # noqa: E402

HOLD = {"noise": ["gaussian_noise", "impulse_noise"], "resolution": ["pixelate", "motion_blur"]}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def to_x(X01, bb, stats):
    t = torch.from_numpy(X01.transpose(0, 3, 1, 2).copy()).to(DEV)
    if bb == "resnet50":
        t = F.interpolate(t, size=(128, 128), mode="bilinear", align_corners=False)
    return ((t - stats[0]) / stats[1]).contiguous(memory_format=torch.channels_last)


def build(bb, nc):
    if bb == "scratch":
        return D.build_resnet(nc)
    import torchvision as tv
    m = tv.models.resnet50(weights="IMAGENET1K_V2"); m.fc = torch.nn.Linear(2048, nc)
    return m


def layers(m, bb):
    return [m.layer1, m.layer2, m.layer3, m.layer4] if bb == "resnet50" else [m[k] for k in (2, 3, 4, 5, 6)]


def amp():
    return torch.autocast(DEV, torch.float16 if DEV == "cuda" else torch.bfloat16)


def train(seed, X, Y, a, stats, nc, ck):
    m = build(a.backbone, nc)
    if ck.exists():
        m.load_state_dict(torch.load(ck, map_location="cpu")); return m.to(DEV).eval()
    torch.manual_seed(seed); m = build(a.backbone, nc)
    m = m.to(DEV, memory_format=torch.channels_last); rs = np.random.RandomState(seed); bs = 128; n = len(X) // bs
    lr = 3e-3 if a.backbone == "scratch" else 5e-4
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=5e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=a.epochs * n)
    sc = torch.amp.GradScaler(DEV, enabled=DEV == "cuda"); yb = torch.from_numpy(Y).to(DEV)
    for ep in range(a.epochs):
        m.train(); p = np.random.RandomState(seed * 100 + ep).permutation(len(X)); tot = 0.
        for i in range(n):
            j = p[i * bs:(i + 1) * bs]; x = D.augment(to_x(X[j], a.backbone, stats), rs)
            with amp(): o = m(x)
            l = F.cross_entropy(o.float(), yb[torch.from_numpy(j).to(DEV)])
            opt.zero_grad(); sc.scale(l).backward(); sc.step(opt); sc.update(); sch.step(); tot += float(l.detach())
        print(f"    {ck.stem} epoch {ep + 1}/{a.epochs} loss {tot / n:.3f}", flush=True)
    ck.parent.mkdir(parents=True, exist_ok=True); torch.save(m.state_dict(), ck)
    return m.eval()


@torch.no_grad()
def forward(m, X, bb, stats):
    """logits + pooled channel mean (and std for the small net) at several depths"""
    got = []
    def hook(_, __, o):
        o = o.float(); f = [o.mean((2, 3))] + ([o.std((2, 3))] if bb == "scratch" else [])
        got.append(torch.cat(f, 1).cpu())
    hs = [l.register_forward_hook(hook) for l in layers(m, bb)]; L, Fs = [], []
    for i in range(0, len(X), 256):
        got.clear()
        with amp(): o = m(to_x(X[i:i + 256], bb, stats))
        L.append(o.float().cpu().numpy()); Fs.append([g.numpy() for g in got])
    for h in hs: h.remove()
    return np.concatenate(L), [np.concatenate([f[k] for f in Fs]) for k in range(len(hs))]


class Density:
    """Distances to CLEAN training features. maha: log Mahalanobis. knn: mean of 10 nearest.
    fit: per depth, squared distance to the named class (own shape) and to the nearest class (shared shape)."""
    def __init__(s, Fs, y, nc):
        s.p = []; s.c = []
        for f in Fs:
            mu, sd = f.mean(0), f.std(0) + 1e-6; z = (f - mu) / sd; cm = np.stack([z[y == c].mean(0) for c in range(nc)])
            W = np.linalg.inv(np.cov((z - cm[y]).T) + .05 * np.eye(z.shape[1]))
            U = np.linalg.svd(z, full_matrices=False)[2][:64].T; zp, cp = z @ U, cm @ U; wp = np.cov((zp - cp[y]).T); I = np.eye(U.shape[1])
            X = [np.linalg.inv(.5 * np.cov((zp[y == c] - cp[c]).T) + .5 * wp + .05 * I) for c in range(nc)]
            s.c.append((cm, W, U, cp, X))
        for f in Fs:
            mu, sd = f.mean(0), f.std(0) + 1e-6; z = (f - mu) / sd
            P = np.linalg.inv(np.cov(z.T) + 0.05 * np.eye(z.shape[1])).astype(np.float32)
            ref = torch.from_numpy(f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)).float().to(DEV)
            s.p.append((mu, sd, P, ref))

    def maha(s, Fs):
        o = []
        for f, (mu, sd, P, _) in zip(Fs, s.p):
            z = ((f - mu) / sd).astype(np.float32); o.append(np.log(np.maximum(((z @ P) * z).sum(1), 1e-9)))
        return np.stack(o, 1)

    def fit(s, Fs, c):
        own, lee = [], []
        for f, (mu, sd, *_), (cm, W, U, cp, X) in zip(Fs, s.p, s.c):
            z = (f - mu) / sd; zp = z @ U; o = np.empty(len(z))
            for k in np.unique(c):
                d = zp[c == k] - cp[k]; o[c == k] = ((d @ X[k]) * d).sum(1)
            A = cm @ W; lee.append(((z @ W) * z).sum(1) + (-2 * z @ A.T + (A * cm).sum(1)).min(1)); own.append(o)
        return np.stack(own, 1), np.stack(lee, 1)

    def knn(s, Fs, k=10):
        o = []
        for f, (*_, ref) in zip(Fs, s.p):
            q = torch.from_numpy(f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)).float().to(DEV)
            o.append(torch.cat([torch.cdist(b, ref).topk(k, 1, largest=False)[0].mean(1) for b in q.split(1024)]).cpu().numpy())
        return np.stack(o, 1)


def pctl(ref, x):
    return (np.searchsorted(np.sort(ref), x, side="right") + 1) / (len(ref) + 1)


def weakest_link(V, a=1.0, lee=False):
    """V = (logits, own, lee) of clean validation images. Returns a scoring function."""
    LV, OV, NV = V; cv = LV.argmax(1); conf = lambda L: D.softmax(L).max(1)
    def score_(L, O, N_):
        c = L.argmax(1); ps = []
        for k in range(OV.shape[1]):
            if lee: ps.append(pctl(-NV[:, k], -N_[:, k])); continue
            g = pctl(-OV[:, k], -O[:, k]); o = g.copy()
            for q in np.unique(c):  # percentile among clean images given the same class, shrunk to the overall one
                j = cv == q; w = j.sum() / (j.sum() + 20)
                if j.any(): o[c == q] = w * pctl(-OV[j, k], -O[c == q, k]) + (1 - w) * g[c == q]
            ps.append(o)
        return np.minimum(pctl(conf(LV), conf(L)), a * np.min(ps, 0))
    return score_


def fit_dac(L, S, y, w):
    """T(x) = w0 + sum_l w_l * s_l(x), all weights >= 0; weighted squared error on probabilities."""
    sc = S.mean(0) + 1e-9
    Lt, St, yt, wt = (torch.tensor(v, dtype=torch.float32) for v in (L, S / sc, y, w / w.mean()))
    Yt = F.one_hot(yt.long(), L.shape[1]).float(); q = torch.zeros(S.shape[1] + 1, requires_grad=True)
    opt = torch.optim.Adam([q], lr=0.05)
    for _ in range(400):
        v = F.softplus(q); T = v[0] + St @ v[1:] + 1e-2
        loss = (wt * ((torch.softmax(Lt / T[:, None], 1) - Yt) ** 2).sum(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    v = F.softplus(q).detach().numpy()
    return lambda L_, S_: D.softmax(L_ / (v[0] + (S_ / sc) @ v[1:] + 1e-2)[:, None]).max(1)


def out_feats(L):
    p = D.softmax(L); sl = np.sort(L, 1); mx = L.max(1)
    return np.stack([sl[:, -1], sl[:, -1] - sl[:, -2], np.log(np.exp(L - mx[:, None]).sum(1)) + mx,
                     -(p * np.log(p + 1e-12)).sum(1), p.max(1)], 1)


def score(c, ok, thr):
    acc = c >= thr
    return dict(acc=ok.mean(), silent=(acc & ~ok).mean(), accept=acc.mean(), useful=(acc & ok).mean(),
                confident_wrong=((c >= .9) & ~ok).mean(), cov90=(c >= .9).mean(),
                ece=rc.expected_calibration_error(c, ok), aurc=rc.risk_coverage(c, ok)["aurc"])


def damaged(X, axs, seed):
    for ax in axs:
        for lv in AXES[ax]:
            if float(lv) == 0 or (ax == "resolution" and lv == 1): continue
            yield degrade(X, ax, lv, np.random.RandomState(seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="resisc45", choices=list(D.DATASETS)); ap.add_argument("--backbone", default="resnet50", choices=["scratch", "resnet50"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4]); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=10000); ap.add_argument("--hold", nargs="+", default=["noise", "resolution"], choices=list(HOLD))
    ap.add_argument("--n-eval", type=int, default=0, help="cap test images (0 = all)")
    ap.add_argument("--no-aug", action="store_true"); ap.add_argument("--ckpt", default="saves/damage_aware"); ap.add_argument("--out", default="results/track_c_damage_aware")
    a = ap.parse_args(); t0 = time.time(); tag = f"{a.dataset}_{a.backbone}"
    if DEV == "cpu": torch.set_num_threads(4)
    print("device", DEV, tag, flush=True)
    cfg = D.DATASETS[a.dataset]; dd = R / "data" / a.dataset; nc = len(cfg["classes"])
    f = lambda u: (u / 255.).astype(np.float32)
    Xu, Y = D.load_split_ds("train", dd, cfg); Xe, Ye = D.load_split_ds("test", dd, cfg)
    p = np.random.RandomState(12345).permutation(len(Xu)); nv = int(.1 * len(Xu)); v, t = p[:nv], p[nv:]
    # val is split in two: `fit` trains the confidence methods, `thr` only sets thresholds
    Xv, Yv, Xt, Yt = f(Xu[v]), Y[v], f(Xu[t]), Y[t]; h = nv // 2
    flat = Xt.reshape(-1, 3); mu, sd = flat.mean(0, dtype=np.float64), flat.std(0, dtype=np.float64) + 1e-6
    if a.backbone == "resnet50": mu, sd = np.array([.485, .456, .406]), np.array([.229, .224, .225])
    stats = [torch.tensor(q, dtype=torch.float32, device=DEV).view(1, 3, 1, 1) for q in (mu, sd)]
    Xt, Yt = Xt[:a.n_train], Yt[:a.n_train]; ne = a.n_eval or None
    tests = {"clean": (f(Xe[:ne]), Ye[:ne])}
    for c in D.CORRUPTIONS:
        q, yq = D.load_corruption(c, dd, cfg); tests[c] = (f(q[:ne]), yq[:ne])
    print(f"data ready {time.time() - t0:.0f}s train {len(Xt)} val {nv} test {len(tests['clean'][0])}", flush=True)
    res = {ho: {n: {} for n in tests} for ho in a.hold}; probs = {n: [] for n in [*tests, "_thr"]}
    for s in a.seeds:
        m = train(s, Xt, Yt, a, stats, nc, Path(a.ckpt) / f"{tag}_clean_s{s}.pt")
        ref = np.random.RandomState(s).choice(len(Xt), min(6000, len(Xt)), replace=False)
        fw = lambda X, m=m: forward(m, X, a.backbone, stats)
        dn = Density(fw(Xt[ref])[1], Yt[ref], nc); enc = lambda X: (lambda L, Fs: (L, dn.maha(Fs), dn.knn(Fs), *dn.fit(Fs, L.argmax(1))))(*fw(X))
        Vc = enc(Xv); Vf = [q[:h] for q in Vc]; Vt = [q[h:] for q in Vc]; yf = Yv[:h]
        E = {n: enc(X) for n, (X, _) in tests.items()}
        for n in E: probs[n].append(D.softmax(E[n][0]))
        probs["_thr"].append(D.softmax(Vt[0]))
        dam = {ax: [enc(X) for X in damaged(Xv[:h], [ax], 77 + s)] for ax in AXES}
        for ho in a.hold:
            seen = [ax for ax in AXES if ax != ho]; reps = [Vf] + [e for ax in seen for e in dam[ax]]; k = len(reps) - 1
            L, G, K = (np.concatenate([r[i] for r in reps]) for i in range(3)); yy = np.tile(yf, k + 1); ok = L.argmax(1) == yy
            w = np.r_[np.full(h, float(k)), np.ones(h * k)]  # clean and damaged weigh the same
            Ts = np.geomspace(.3, 30, 80); ix = np.arange(len(yy))
            Td = Ts[np.argmin([-(w * np.log(D.softmax(L, q)[ix, yy] + 1e-12)).sum() for q in Ts])]; Tc = D.fit_temperature(Vf[0], yf)
            lr = lambda X: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(X, ok, logisticregression__sample_weight=w)
            ho_, hf_ = lr(out_feats(L)), lr(np.c_[out_feats(L), G]); g0 = Vf[1].max(1); q95 = np.quantile(g0, .95); gs = q95 - np.median(g0)
            gate = lambda L_, G_: 1 / nc + np.exp(-np.maximum(0, G_.max(1) - q95) / gs) * (D.softmax(L_).max(1) - 1 / nc)
            dc = fit_dac(Vf[0], Vf[2], yf, np.ones(h)); dd_ = fit_dac(L, K, yy, w)
            lk = {q: weakest_link((Vf[0], Vf[3], Vf[4]), **kw) for q, kw in (("LEE", dict(lee=True)), ("LINK4", dict(a=4.)), ("LINK", {}))}
            M = {"raw": lambda L, G, K: D.softmax(L).max(1), "T_clean": lambda L, G, K: D.softmax(L, Tc).max(1),
                 "T_degr": lambda L, G, K: D.softmax(L, Td).max(1), "GATE": lambda L, G, K: gate(L, G),
                 "DAC_clean": lambda L, G, K: dc(L, K), "DAC_degr": lambda L, G, K: dd_(L, K),
                 "HEAD_out": lambda L, G, K: ho_.predict_proba(out_feats(L))[:, 1],
                 "DAH": lambda L, G, K: hf_.predict_proba(np.c_[out_feats(L), G])[:, 1]}
            M = {q: (lambda e, fn=fn: fn(*e[:3])) for q, fn in M.items()}
            M.update({q: (lambda e, fn=fn: fn(e[0], e[3], e[4])) for q, fn in lk.items()})
            for name, fn in M.items():
                thr = np.quantile(fn(Vt), .2)
                for n in tests: res[ho][n].setdefault(name, []).append(score(fn(E[n]), E[n][0].argmax(1) == tests[n][1], thr))
            if not a.no_aug:
                rs = np.random.RandomState(500 + s); Xa = Xt.copy(); grp = rs.randint(0, 2 * len(seen), len(Xt))
                for i, ax in enumerate(seen):
                    idx = np.where(grp == i)[0]; pick = rs.randint(0, len(AXES[ax]), len(idx))
                    for j, lv in enumerate(AXES[ax]):
                        z = idx[pick == j]
                        if len(z): Xa[z] = degrade(Xt[z], ax, lv, rs)
                ma = train(s, Xa, Yt, a, stats, nc, Path(a.ckpt) / f"{tag}_aug-no-{ho}_s{s}.pt"); del Xa
                thr = np.quantile(D.softmax(fw(Xv[h:], ma)[0]).max(1), .2)
                for n, (X, y) in tests.items():
                    La = fw(X, ma)[0]; res[ho][n].setdefault("AUG", []).append(score(D.softmax(La).max(1), La.argmax(1) == y, thr))
        print(f"  seed {s} done {time.time() - t0:.0f}s", flush=True)
    if len(a.seeds) > 1:
        thr = np.quantile(np.mean(probs["_thr"], 0).max(1), .2)
        for ho in a.hold:
            for n, (_, y) in tests.items():
                q = np.mean(probs[n], 0); res[ho][n]["ENS"] = [score(q.max(1), q.argmax(1) == y, thr)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.json").write_text(json.dumps(dict(config=vars(a), results=res), indent=1, default=float))
    names = [q for q in ("raw", "T_clean", "T_degr", "GATE", "HEAD_out", "DAC_clean", "DAC_degr", "AUG", "ENS", "DAH", "LEE", "LINK4", "LINK") if q in res[a.hold[0]]["clean"]]
    MD = [f"# Damage-aware confidence: {a.dataset}, {a.backbone}, {len(a.seeds)} seeds\n",
          "Every method accepts 80% of clean validation images. Mean ± std over seeds; ENS is one ensemble, so it has no spread.\n"]
    for ho in a.hold:
        for mt, tt in (("silent", "Silent errors: accepted AND wrong (lower is better)"), ("useful", "Accepted and right (higher is better)"),
                       ("confident_wrong", "Confidence ≥ 0.9 and wrong (not meaningful for LEE/LINK, which output percentiles)"), ("ece", "Calibration error (ECE; same caveat)"), ("aurc", "AURC (lower is better)")):
            MD += [f"\n## Left out while fitting: {ho} — {tt}\n", "| test set | accuracy | " + " | ".join(names) + " |", "|---" * (len(names) + 2) + "|"]
            for n in tests:
                r = res[ho][n]; star = " **(unseen)**" if n in HOLD[ho] else ""
                cell = lambda q: f"{np.mean([z[mt] for z in r[q]]):.3f}" + (f"±{np.std([z[mt] for z in r[q]], ddof=1):.3f}" if len(r[q]) > 1 else "")
                MD.append(f"| {n}{star} | {np.mean([z['acc'] for z in r['raw']]):.2f} | " + " | ".join(map(cell, names)) + " |")
    (out / f"{tag}.md").write_text("\n".join(MD) + "\n"); print("\n".join(MD)); print(f"DONE {time.time() - t0:.0f}s -> {out}/{tag}.md")


if __name__ == "__main__":
    main()
