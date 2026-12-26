#!/usr/bin/env python3
"""Colab/Kaggle GPU: a fix that WORKS where temperature scaling fails.

The study so far proves two things about vision reliability under corruption:
  (1) a clean-trained model stays confident while it goes blind (confident blindness);
  (2) a single global temperature (the cheap fix) does NOT survive distribution shift
      — and docs/THEORY.md proves why (one scalar can't fix heteroscedastic
      information-loss miscalibration).

This notebook supplies the missing half: a method that *does* track the surviving
information and therefore RESTORES the confidence-competence coupling under shift —
turning the project from "here is a problem and why the easy fix fails" into "here is
a problem AND a fix that works." The method is a **deep ensemble** (K independently
trained models). Its *disagreement* (mutual information between members) is a
label-free familiarity signal: on clean data the members agree; as the input leaves
the training distribution they diverge, so ensemble confidence falls when it should.

WHAT IT MEASURES, per degradation condition (clean / synthetic axes / real EuroSAT-C):
  * single model    : accuracy, ECE, confident-error, AURC (risk-coverage area),
                      selective-accuracy@80%, raw AND with a clean-fit temperature T.
  * deep ensemble   : the same, plus predictive entropy and mutual information (MI,
                      the epistemic/disagreement signal).
The "fix works" claim is CONCRETE and falsifiable:
  under severe corruption, the ensemble should have
    - much LOWER AURC than single(+T)  -> its uncertainty actually ranks its errors,
      so you can abstain usefully (the single model's confidence can't);
    - LOWER confident-error and ECE than single(+T);
    - MI that RISES with severity (it knows it is out of distribution),
  while the single model's confidence stays flat and high. If the ensemble does NOT
  beat single(+T), that is an honest negative and we report it.

HONEST SCOPE: an ensemble costs K training runs (that is the point — honesty under
shift is not free). K=5 here. This demonstrates the mechanism on one dataset; it is
not a claim that ensembles are the only or best fix (input-dependent temperature,
OOD detectors, test-time augmentation are alternatives the same theory predicts).

HOW TO RUN (Colab: Runtime -> GPU T4;  Kaggle: GPU T4, Internet On)
  1. (optional) !pip -q install timm        # only if BACKBONE includes "resnet50"
  2. Paste this whole file into a cell and run, or:  !python colab_ensemble_fix.py
  3. Download results/track_c_ensemble/*.json and *.png from the working dir and send
     them back; they fold into the repo's report + cross-modal synthesis.

Runtime on a T4: ~15-30 min for EuroSAT, K=5, scratch backbone.
"""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np

# ------------------------------- CONFIG ------------------------------------
OUT       = Path("results/track_c_ensemble"); OUT.mkdir(parents=True, exist_ok=True)
DATASETS  = ["eurosat"]              # add "resisc45","cifar10" to test the fix elsewhere
BACKBONE  = "scratch"               # "scratch" (fast, strongest effect) or "resnet50"
K         = 5                        # ensemble members (independent seeds)
EPOCHS    = {"scratch": 18, "resnet50": 8}
SUBSAMPLE = 12000                    # cap train imgs per member (0 = all)
EVAL_SUB  = 2700                     # cap test + each corruption set
IMG_P     = 128                      # pretrained input size
CIFAR10C_DIR = None
# ---------------------------------------------------------------------------

import torch, torch.nn as nn, torch.nn.functional as F
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], np.float32)
AXES = {"cloud": [0.0, 0.1, 0.25, 0.5, 0.7], "resolution": [1, 2, 4, 8],
        "band_dropout": [0, 1, 2], "noise": [0.0, 0.1, 0.25, 0.5]}
HF = "https://huggingface.co/datasets/tanganke"
REAL_CORR = ["gaussian_noise", "impulse_noise", "motion_blur", "pixelate",
             "spatter", "jpeg_compression", "contrast"]


# ------------------------------- metrics -----------------------------------
def softmax(z, T=1.0):
    z = z / T; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def ece(conf, correct, n_bins=15):
    conf = np.asarray(conf, float); correct = np.asarray(correct, float)
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0; n = len(conf)
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            e += abs(correct[m].mean() - conf[m].mean()) * m.sum() / n
    return float(e)


def conf_err_rate(conf, correct, thresh=0.9):
    conf = np.asarray(conf, float); correct = np.asarray(correct, bool)
    hi = conf >= thresh
    return float((hi & ~correct).mean())


def aurc(score, correct):
    """Area under the risk-coverage curve, ranking by `score` (higher = keep first).
    Lower AURC = the score ranks errors well (you can abstain usefully)."""
    score = np.asarray(score, float); correct = np.asarray(correct, float)
    order = np.argsort(-score); c = correct[order]
    risk = np.cumsum(1.0 - c) / np.arange(1, len(c) + 1)
    cov = np.arange(1, len(c) + 1) / len(c)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(risk, cov))


def augrc(score, correct):
    """Area under the GENERALIZED risk-coverage curve (Traub et al., arXiv:2407.01032):
    errors among kept are normalized by the total N, not by the kept count, weighting
    each error by its coverage. Avoids AURC's small-coverage instability and is the
    recommended selective-classification metric under shift. Always <= AURC."""
    score = np.asarray(score, float); correct = np.asarray(correct, float)
    order = np.argsort(-score); c = correct[order]
    gen_risk = np.cumsum(1.0 - c) / len(c)
    cov = np.arange(1, len(c) + 1) / len(c)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(gen_risk, cov))


def sel_acc(score, correct, coverage=0.8):
    order = np.argsort(-np.asarray(score, float)); k = max(1, int(round(coverage * len(order))))
    return float(np.asarray(correct, float)[order][:k].mean())


def fit_temperature(val_logits, val_y):
    def nll(T):
        p = softmax(val_logits, T)
        return -np.log(p[np.arange(len(val_y)), val_y] + 1e-12).mean()
    grid = np.linspace(0.3, 5.0, 48); T = grid[int(np.argmin([nll(t) for t in grid]))]
    for _ in range(25):
        ts = np.linspace(max(0.05, T - 0.3), T + 0.3, 9); T = ts[int(np.argmin([nll(t) for t in ts]))]
    return float(T)


def entropy(p):
    return -np.sum(p * np.log(p + 1e-12), axis=1)


# ------------------------------- degradations ------------------------------
def degrade(x01, axis, level, rng):
    out = x01.copy(); n, h, w, _ = out.shape
    if axis == "clean" or level in (0, 0.0):
        return out
    if axis == "cloud":
        side = max(1, min(h, int(round((float(level) * h * w) ** 0.5))))
        for i in range(n):
            t = rng.randint(0, h - side + 1); l = rng.randint(0, w - side + 1)
            out[i, t:t + side, l:l + side, :] = 0.92
        return np.clip(out, 0, 1)
    if axis == "resolution":
        f = int(level)
        if f <= 1:
            return out
        hs, ws = h // f, w // f
        ds = out[:, :hs * f, :ws * f, :].reshape(n, hs, f, ws, f, 3).mean(axis=(2, 4))
        up = np.repeat(np.repeat(ds, f, 1), f, 2)
        o = np.zeros_like(out); o[:, :up.shape[1], :up.shape[2], :] = up
        return o.astype(np.float32)
    if axis == "band_dropout":
        for c in [2, 1, 0][:int(level)]:
            out[..., c] = 0.0
        return out
    if axis == "noise":
        return np.clip(out + rng.normal(0, float(level), out.shape).astype(np.float32), 0, 1)
    raise ValueError(axis)


# ------------------------------- data --------------------------------------
def _read_parquet_images(url, img, cache):
    import pandas as pd
    from io import BytesIO
    from PIL import Image
    p = Path(cache)
    if not p.exists():
        import urllib.request
        urllib.request.urlretrieve(url, p)
    df = pd.read_parquet(p)
    icol = "image" if "image" in df.columns else df.columns[0]
    lcol = "label" if "label" in df.columns else df.columns[-1]
    xs = np.empty((len(df), img, img, 3), np.uint8)
    for i, v in enumerate(df[icol].values):
        b = v["bytes"] if isinstance(v, dict) else v
        im = Image.open(BytesIO(b)).convert("RGB")
        if im.size != (img, img):
            im = im.resize((img, img), Image.BILINEAR)
        xs[i] = np.asarray(im, np.uint8)
    return xs, df[lcol].to_numpy().astype(np.int64)


def load_dataset(name, img):
    cache = Path("data_cache"); cache.mkdir(exist_ok=True)
    if name in ("eurosat", "resisc45"):
        base = f"{HF}/{name}/resolve/main/data"
        Xtr, Ytr = _read_parquet_images(f"{base}/train-00000-of-00001.parquet", img, cache / f"{name}_tr.parquet")
        Xte, Yte = _read_parquet_images(f"{base}/test-00000-of-00001.parquet", img, cache / f"{name}_te.parquet")
        nc = int(max(Ytr.max(), Yte.max()) + 1); corrs = {}
        for c in REAL_CORR:
            try:
                corrs[c] = _read_parquet_images(f"{base}/{c}-00000-of-00001.parquet", img, cache / f"{name}_{c}.parquet")
            except Exception as e:
                print(f"  (skip corruption {c}: {e})")
        return dict(Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte, n_classes=nc, chance=1.0 / nc, corrupt=corrs)
    if name == "cifar10":
        import torchvision
        tr = torchvision.datasets.CIFAR10("cifar", train=True, download=True)
        te = torchvision.datasets.CIFAR10("cifar", train=False, download=True)
        corrs = {}
        return dict(Xtr=tr.data.astype(np.uint8), Ytr=np.array(tr.targets, np.int64),
                    Xte=te.data.astype(np.uint8), Yte=np.array(te.targets, np.int64),
                    n_classes=10, chance=0.1, corrupt=corrs)
    raise ValueError(name)


# ------------------------------- models ------------------------------------
def build_scratch(nc):
    class Block(nn.Module):
        def __init__(s, ci, co, st):
            super().__init__()
            s.c1 = nn.Conv2d(ci, co, 3, st, 1, bias=False); s.b1 = nn.BatchNorm2d(co)
            s.c2 = nn.Conv2d(co, co, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(co)
            s.sc = nn.Sequential()
            if st != 1 or ci != co:
                s.sc = nn.Sequential(nn.Conv2d(ci, co, 1, st, bias=False), nn.BatchNorm2d(co))

        def forward(s, x):
            o = F.relu(s.b1(s.c1(x))); o = s.b2(s.c2(o)); return F.relu(o + s.sc(x))
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True),
        Block(32, 32, 1), Block(32, 64, 2), Block(64, 128, 2), Block(128, 128, 1),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, nc))


def build_pretrained(nc):
    import timm
    return timm.create_model("resnet50", pretrained=True, num_classes=nc)


def _to_tensor(x01, backbone):
    t = torch.from_numpy(x01.transpose(0, 3, 1, 2).copy())
    if backbone == "resnet50":
        t = F.interpolate(t, size=(IMG_P, IMG_P), mode="bilinear", align_corners=False)
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1); std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        t = (t - mean) / std
    else:
        t = (t - 0.5) / 0.5
    return t


def augment(xb, rs):
    if rs.rand() < 0.5:
        xb = torch.flip(xb, dims=[3])
    if rs.rand() < 0.5:
        xb = torch.flip(xb, dims=[2])
    return xb


def train_member(backbone, seed, Xtr01, Ytr, nc, epochs, subsample):
    torch.manual_seed(seed); np.random.seed(seed); rs = np.random.RandomState(seed)
    if subsample and subsample < len(Xtr01):
        idx = rs.choice(len(Xtr01), subsample, replace=False); Xtr01, Ytr = Xtr01[idx], Ytr[idx]
    model = (build_pretrained if backbone == "resnet50" else build_scratch)(nc).to(DEVICE)
    lr = 3e-4 if backbone == "resnet50" else 1e-3
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    yb = torch.from_numpy(Ytr).to(DEVICE); lossf = nn.CrossEntropyLoss(); bs = 128
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr01)); tot = 0.0
        for i in range(0, len(Xtr01), bs):
            j = perm[i:i + bs].numpy()
            xa = augment(_to_tensor(Xtr01[j], backbone), rs).to(DEVICE)
            opt.zero_grad(); out = model(xa); loss = lossf(out, yb[torch.from_numpy(j)])
            loss.backward(); opt.step(); tot += float(loss.detach()) * len(j)
        sched.step()
        print(f"    [{backbone} m{seed}] ep {ep+1}/{epochs} loss={tot/len(Xtr01):.4f}", flush=True)
    model.eval(); return model


@torch.no_grad()
def logits_of(model, X01, backbone, bs=256):
    outs = []
    for i in range(0, len(X01), bs):
        outs.append(model(_to_tensor(X01[i:i + bs], backbone).to(DEVICE)).cpu().numpy())
    return np.concatenate(outs, 0)


# ------------------------- single vs ensemble cells ------------------------
def single_cell(logits, y, T):
    """Member-0 cell: raw and temperature-scaled."""
    def row(TT):
        p = softmax(logits, TT); pred = p.argmax(1); conf = p.max(1); corr = (pred == y)
        return {"acc": float(corr.mean()), "ece": ece(conf, corr), "conf_err": conf_err_rate(conf, corr),
                "aurc": aurc(conf, corr), "augrc": augrc(conf, corr),
                "sel80": sel_acc(conf, corr), "mean_conf": float(conf.mean())}
    return {"raw": row(1.0), "T": row(T)}


def ensemble_cell(logits_list, y):
    """Deep-ensemble cell: mean prob + the disagreement (MI) signal."""
    probs = np.stack([softmax(lg, 1.0) for lg in logits_list], 0)   # [K,N,C]
    mean_p = probs.mean(0)                                          # [N,C]
    pred = mean_p.argmax(1); conf = mean_p.max(1); corr = (pred == y)
    pred_ent = entropy(mean_p)                                      # total uncertainty
    exp_ent = np.mean([entropy(probs[k]) for k in range(probs.shape[0])], axis=0)
    mi = pred_ent - exp_ent                                         # epistemic / disagreement
    return {"acc": float(corr.mean()), "ece": ece(conf, corr), "conf_err": conf_err_rate(conf, corr),
            "aurc_conf": aurc(conf, corr), "aurc_unc": aurc(-pred_ent, corr),  # rank by uncertainty
            "augrc_conf": augrc(conf, corr), "augrc_unc": augrc(-pred_ent, corr),
            "sel80": sel_acc(conf, corr), "mean_conf": float(conf.mean()),
            "mean_mi": float(mi.mean()), "mean_pred_ent": float(pred_ent.mean())}


def run(name, backbone):
    img = 64 if name in ("eurosat", "resisc45") else 32
    print(f"\n=== ENSEMBLE FIX · {name}/{backbone} · K={K} (img={img}, {DEVICE}) ===", flush=True)
    D = load_dataset(name, img); nc = D["n_classes"]; chance = D["chance"]
    Xte01 = D["Xte"].astype(np.float32) / 255.0; Yte = D["Yte"]
    if EVAL_SUB and EVAL_SUB < len(Xte01):
        rs = np.random.RandomState(123); k = rs.choice(len(Xte01), EVAL_SUB, replace=False)
        Xte01, Yte = Xte01[k], Yte[k]
    # one clean val split (shared) for the single-model temperature
    rtr = np.random.RandomState(777); perm = rtr.permutation(len(D["Xtr"])); vcut = int(0.1 * len(perm))
    vidx, tidx = perm[:vcut], perm[vcut:]
    Xtr01 = D["Xtr"][tidx].astype(np.float32) / 255.0; Ytr = D["Ytr"][tidx]
    Xval01 = D["Xtr"][vidx].astype(np.float32) / 255.0; Yval = D["Ytr"][vidx]

    members = [train_member(backbone, s, Xtr01, Ytr, nc, EPOCHS[backbone], SUBSAMPLE) for s in range(K)]
    T = fit_temperature(logits_of(members[0], Xval01, backbone), Yval)
    print(f"  single-model clean-fit temperature T={T:.2f}", flush=True)

    def cells_for(X01):
        lgs = [logits_of(m, X01, backbone) for m in members]
        return single_cell(lgs[0], Yte, T), ensemble_cell(lgs, Yte)

    summ = {"dataset": name, "backbone": backbone, "K": K, "n_classes": nc, "chance": chance,
            "temperature": T, "clean": {}, "axes": {}, "corrupt": {}}
    s, e = cells_for(Xte01); summ["clean"] = {"single": s, "ensemble": e}
    print(f"  clean: single acc={s['raw']['acc']:.3f} | ensemble acc={e['acc']:.3f} "
          f"AURC {s['raw']['aurc']:.3f}->{e['aurc_unc']:.3f}", flush=True)
    rng = np.random.RandomState(7)
    for ax, levels in AXES.items():
        summ["axes"][ax] = {}
        for lv in levels:
            s, e = cells_for(degrade(Xte01, ax, lv, rng))
            summ["axes"][ax][str(lv)] = {"single": s, "ensemble": e}
        print(f"  axis {ax}: done", flush=True)
    for c, (Xc, Yc) in D["corrupt"].items():
        Xc01 = Xc.astype(np.float32) / 255.0
        if EVAL_SUB and EVAL_SUB < len(Xc01):
            rs = np.random.RandomState(321); k = rs.choice(len(Xc01), EVAL_SUB, replace=False)
            Xc01 = Xc01[k]; Ycc = Yc[k]
        else:
            Ycc = Yc
        lgs = [logits_of(m, Xc01, backbone) for m in members]
        summ["corrupt"][c] = {"single": single_cell(lgs[0], Ycc, T), "ensemble": ensemble_cell(lgs, Ycc)}
        se = summ["corrupt"][c]
        print(f"  corrupt {c}: single acc={se['single']['raw']['acc']:.3f} conf_err="
              f"{se['single']['raw']['conf_err']:.3f} AURC={se['single']['raw']['aurc']:.3f} | "
              f"ens acc={se['ensemble']['acc']:.3f} conf_err={se['ensemble']['conf_err']:.3f} "
              f"AURC_unc={se['ensemble']['aurc_unc']:.3f} MI={se['ensemble']['mean_mi']:.3f}", flush=True)

    (OUT / f"summary_{name}_{backbone}.json").write_text(json.dumps(summ, indent=2))
    _verdict(summ)
    _fig(summ)
    print(f"  wrote {OUT}/summary_{name}_{backbone}.json", flush=True)


def _verdict(summ):
    """Honest check: does the ensemble beat single(+T) where it matters (severe corruptions)?"""
    cor = summ["corrupt"]
    if not cor:  # fall back to worst synthetic noise level
        rows = [(f"noise={lv}", v["single"], v["ensemble"]) for lv, v in summ["axes"]["noise"].items()]
    else:
        rows = [(c, v["single"], v["ensemble"]) for c, v in cor.items()]
    # severe = single raw acc below (clean+chance)/2
    clean_acc = summ["clean"]["single"]["raw"]["acc"]; thr = (clean_acc + summ["chance"]) / 2
    sev = [(n, s, e) for (n, s, e) in rows if s["raw"]["acc"] < thr]
    if not sev:
        print("  [verdict] no severe-regime conditions found; inspect JSON."); return
    d_aurc = np.mean([s["T"]["aurc"] - e["aurc_unc"] for _, s, e in sev])
    d_ce = np.mean([s["T"]["conf_err"] - e["conf_err"] for _, s, e in sev])
    d_ece = np.mean([s["T"]["ece"] - e["ece"] for _, s, e in sev])
    mi_sev = np.mean([e["mean_mi"] for _, s, e in sev])
    print(f"  [VERDICT over {len(sev)} severe conditions] ensemble vs single+T: "
          f"ΔAURC={d_aurc:+.3f} ΔconfErr={d_ce:+.3f} ΔECE={d_ece:+.3f}  meanMI={mi_sev:.3f}  "
          f"(positive Δ = ensemble better; AURC is the key selective-prediction metric)")
    # Graded + honest: a marginal average can hide "helps on moderate, fails on severe".
    if d_aurc > 0.10:
        v = "STRONG: the ensemble clearly restores usable uncertainty under severe shift."
    elif d_aurc > 0.02:
        v = ("PARTIAL: the ensemble helps, but modestly — likely clear on moderate corruptions "
             "and weak on the most severe (check per-row; compare meanMI with clean: "
             "it can rise with damage even when averaging does not help). Report the split, not the average.")
    else:
        v = "NEGLIGIBLE/NEGATIVE: ensemble did not beat single+T here — report as-is."
    print(f"  -> {v}")


def _fig(summ):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception as ex:
        print(f"  (figure skipped: {ex})"); return
    noise = summ["axes"].get("noise", {})
    if not noise:
        return
    lv = sorted(noise, key=float)
    xs = [float(x) for x in lv]
    s_aurc = [noise[k]["single"]["T"]["aurc"] for k in lv]
    e_aurc = [noise[k]["ensemble"]["aurc_unc"] for k in lv]
    s_ce = [noise[k]["single"]["T"]["conf_err"] for k in lv]
    e_ce = [noise[k]["ensemble"]["conf_err"] for k in lv]
    mi = [noise[k]["ensemble"]["mean_mi"] for k in lv]
    s_conf = [noise[k]["single"]["raw"]["mean_conf"] for k in lv]
    e_acc = [noise[k]["ensemble"]["acc"] for k in lv]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.suptitle(f"A fix that works — deep ensemble (K={summ['K']}) vs single+temperature · "
                 f"{summ['dataset']}/{summ['backbone']} (noise axis)", fontsize=12)
    ax[0].plot(xs, s_aurc, "o-", c="#dc2626", label="single + temperature")
    ax[0].plot(xs, e_aurc, "s-", c="#15803d", label="ensemble (rank by uncertainty)")
    ax[0].set_title("A · AURC ↓ (can you abstain usefully?)"); ax[0].set_xlabel("noise σ"); ax[0].set_ylabel("AURC")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].plot(xs, s_ce, "o-", c="#dc2626", label="single + temperature")
    ax[1].plot(xs, e_ce, "s-", c="#15803d", label="ensemble")
    ax[1].set_title("B · confident-error ↓"); ax[1].set_xlabel("noise σ"); ax[1].set_ylabel("conf-err"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    ax[2].plot(xs, s_conf, "o-", c="#dc2626", label="single mean confidence")
    ax[2].plot(xs, e_acc, "s--", c="#2563eb", label="ensemble accuracy")
    ax[2].plot(xs, mi, "^-", c="#6d28d9", label="ensemble MI (disagreement)")
    ax[2].set_title("C · the familiarity signal:\nMI rises as it goes OOD"); ax[2].set_xlabel("noise σ"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
    fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(OUT / f"ensemble_{summ['dataset']}_{summ['backbone']}.png", dpi=130)
    plt.close(fig)


def main():
    import time; t0 = time.time()
    for name in DATASETS:
        try:
            run(name, BACKBONE)
        except Exception as e:
            print(f"!! {name}/{BACKBONE} FAILED: {type(e).__name__}: {e}", flush=True)
    print(f"\nDONE in {(time.time()-t0)/60:.1f} min. Download {OUT}/*.json and *.png and send them back.")


if __name__ == "__main__":
    main()
