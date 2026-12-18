#!/usr/bin/env python3
"""
Kaggle / Colab GPU replication of the Track C reliability pipeline.

PURPOSE (two objection-killers for the cross-modal reliability study):
  (G3) Pretrained backbone: repeat the "confidently blind + temperature-scaling-
       fails-under-shift" test with a *pretrained ResNet-50*, not only the small
       from-scratch CNN, to rule out a small-/undertrained-model artifact.
  (G2) Non-EO dataset: run the identical pipeline on CIFAR-10 (a natural-image
       dataset, not Earth observation) to test whether the severe-regime
       confident-blindness holds outside remote sensing.

It emits one summary.json per (dataset, backbone) in the SAME schema as
scripts/track_c_depth.py, so the results drop straight into the repo's
crossmodal_law.py / synthesize_reliability.py without reshaping.

HONEST NOTES:
  * GPU does not make the finding "more true" -- CPU results are already real.
    It kills the "maybe it's a tiny from-scratch model" objection and lets a
    pretrained backbone + a non-EO dataset be run in minutes instead of hours.
  * CIFAR uses the same four synthetic degradation axes (generic: occlusion,
    downsample, channel-drop, gaussian noise). It does NOT use real CIFAR-10-C
    (those live on Zenodo as bulky .npy); add that dataset to the notebook and
    set CIFAR10C_DIR below if you want the real-corruption leg too.

HOW TO RUN ON KAGGLE
  1. New Notebook -> Settings: Accelerator = GPU T4 x1, Internet = ON.
  2. First cell:  !pip -q install timm
  3. Upload this file (Add data -> or paste into a cell) and run:
         !python kaggle_pretrained_vision.py
     or paste the whole file into a cell and call main().
  4. When done, download the *.json and *.png from /kaggle/working (right panel),
     send them back, and they get folded into the repo.

Runtime on a T4 with the defaults below: roughly 20-40 min for all three
datasets x two backbones at SUBSAMPLE=12000, EPOCHS as set.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np

# ----------------------------- CONFIG --------------------------------------
OUT       = Path("/kaggle/working")          # Kaggle output dir (auto-downloadable)
DATASETS  = ["eurosat", "resisc45", "cifar10"]
BACKBONES = ["scratch", "resnet50"]          # resnet50 = ImageNet-pretrained
SEEDS     = [0, 1, 2]
EPOCHS    = {"scratch": 18, "resnet50": 8}    # pretrained needs fewer epochs
SUBSAMPLE = 12000                             # cap train images (per seed); 0 = all
EVAL_SUB  = 2700                              # cap test + each corruption set
IMG_P     = 128                               # input size fed to the pretrained net
CIFAR10C_DIR = None                           # e.g. "/kaggle/input/cifar10-c" to add real CIFAR-10-C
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


# ----------------------------- metrics (inlined) ---------------------------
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


def ci95(vals):
    v = np.asarray(vals, float)
    if len(v) < 2:
        return 0.0
    return float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


def softmax(z, T=1.0):
    z = z / T; z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(val_logits, val_y):
    def nll(T):
        p = softmax(val_logits, T)
        return -np.log(p[np.arange(len(val_y)), val_y] + 1e-12).mean()
    grid = np.linspace(0.3, 5.0, 48); T = grid[int(np.argmin([nll(t) for t in grid]))]
    for _ in range(25):
        ts = np.linspace(max(0.05, T - 0.3), T + 0.3, 9)
        T = ts[int(np.argmin([nll(t) for t in ts]))]
    return float(T)


# ----------------------------- degradations --------------------------------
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


# ----------------------------- data loaders --------------------------------
def _read_parquet_images(url, img, cache):
    import pandas as pd
    p = Path(cache)
    if not p.exists():
        import urllib.request
        urllib.request.urlretrieve(url, p)
    df = pd.read_parquet(p)
    # images stored as HF Image dict {'bytes':...} or raw bytes; labels in 'label'
    from io import BytesIO
    from PIL import Image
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
    """Return dict: Xtr,Ytr,Xte,Yte (uint8/int), n_classes, chance, corruptions{name:(X,Y)} or {}."""
    cache = Path("data_cache"); cache.mkdir(exist_ok=True)
    if name in ("eurosat", "resisc45"):
        base = f"{HF}/{name}/resolve/main/data"
        Xtr, Ytr = _read_parquet_images(f"{base}/train-00000-of-00001.parquet", img, cache / f"{name}_tr.parquet")
        Xte, Yte = _read_parquet_images(f"{base}/test-00000-of-00001.parquet", img, cache / f"{name}_te.parquet")
        nc = int(max(Ytr.max(), Yte.max()) + 1)
        corrs = {}
        for c in REAL_CORR:
            try:
                Xc, Yc = _read_parquet_images(f"{base}/{c}-00000-of-00001.parquet", img, cache / f"{name}_{c}.parquet")
                corrs[c] = (Xc, Yc)
            except Exception as e:
                print(f"  (skip corruption {c}: {e})")
        return dict(Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte, n_classes=nc, chance=1.0 / nc, corrupt=corrs)
    if name == "cifar10":
        import torchvision
        tr = torchvision.datasets.CIFAR10("cifar", train=True, download=True)
        te = torchvision.datasets.CIFAR10("cifar", train=False, download=True)
        Xtr = tr.data.astype(np.uint8); Ytr = np.array(tr.targets, np.int64)
        Xte = te.data.astype(np.uint8); Yte = np.array(te.targets, np.int64)
        corrs = {}
        if CIFAR10C_DIR:  # optional real CIFAR-10-C (.npy per corruption, severity 3 slice)
            d = Path(CIFAR10C_DIR); lab = np.load(d / "labels.npy")[:10000].astype(np.int64)
            for c in ["gaussian_noise", "impulse_noise", "motion_blur", "pixelate", "contrast"]:
                f = d / f"{c}.npy"
                if f.exists():
                    arr = np.load(f)[20000:30000]  # severity 3 block
                    corrs[c] = (arr.astype(np.uint8), lab)
        return dict(Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte, n_classes=10, chance=0.1, corrupt=corrs)
    raise ValueError(name)


# ----------------------------- models --------------------------------------
def build_scratch(n_classes):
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
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, n_classes))


def build_pretrained(n_classes):
    import timm
    m = timm.create_model("resnet50", pretrained=True, num_classes=n_classes)
    return m


def _to_tensor(x01, backbone):
    """x01: [N,H,W,3] float[0,1] -> normalized NCHW tensor; pretrained path resizes to IMG_P + ImageNet norm."""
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


def train(backbone, seed, Xtr01, Ytr, n_classes, epochs, subsample):
    torch.manual_seed(seed); np.random.seed(seed); rs = np.random.RandomState(seed)
    if subsample and subsample < len(Xtr01):
        idx = rs.choice(len(Xtr01), subsample, replace=False); Xtr01, Ytr = Xtr01[idx], Ytr[idx]
    model = (build_pretrained if backbone == "resnet50" else build_scratch)(n_classes).to(DEVICE)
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
        print(f"    [{backbone}] seed {seed} ep {ep+1}/{epochs} loss={tot/len(Xtr01):.4f}", flush=True)
    model.eval(); return model


@torch.no_grad()
def logits_of(model, X01, backbone, bs=256):
    outs = []
    for i in range(0, len(X01), bs):
        t = _to_tensor(X01[i:i + bs], backbone).to(DEVICE)
        outs.append(model(t).cpu().numpy())
    return np.concatenate(outs, 0)


def metrics(logits, y, T=1.0):
    p = softmax(logits, T); pred = p.argmax(1); conf = p.max(1); correct = (pred == y)
    return float(correct.mean()), ece(conf, correct), conf_err_rate(conf, correct)


# ----------------------------- per (dataset,backbone) ----------------------
def run(name, backbone):
    img = 64 if name in ("eurosat", "resisc45") else 32
    print(f"\n=== {name} / {backbone} (img={img}, device={DEVICE}) ===", flush=True)
    D = load_dataset(name, img)
    nc, chance = D["n_classes"], D["chance"]
    Xte01 = (D["Xte"].astype(np.float32) / 255.0)
    Yte = D["Yte"]
    if EVAL_SUB and EVAL_SUB < len(Xte01):
        rs = np.random.RandomState(123); k = rs.choice(len(Xte01), EVAL_SUB, replace=False)
        Xte01, Yte = Xte01[k], Yte[k]

    recs = []
    for seed in SEEDS:
        rtr = np.random.RandomState(1000 + seed)
        # carve a clean val split for temperature fitting
        perm = rtr.permutation(len(D["Xtr"])); vcut = int(0.1 * len(perm))
        vidx, tidx = perm[:vcut], perm[vcut:]
        Xtr01 = D["Xtr"][tidx].astype(np.float32) / 255.0; Ytr = D["Ytr"][tidx]
        Xval01 = D["Xtr"][vidx].astype(np.float32) / 255.0; Yval = D["Ytr"][vidx]
        model = train(backbone, seed, Xtr01, Ytr, nc, EPOCHS[backbone], SUBSAMPLE)

        val_logits = logits_of(model, Xval01, backbone)
        T = fit_temperature(val_logits, Yval)
        cl = logits_of(model, Xte01, backbone)
        a0, e0raw, c0 = metrics(cl, Yte, 1.0); _, e0T, _ = metrics(cl, Yte, T)
        rec = {"T": T, "clean": (a0, e0raw, e0T, c0), "axes": {}, "corrupt": {}}
        rng = np.random.RandomState(7)
        for ax, levels in AXES.items():
            rec["axes"][ax] = {}
            for lv in levels:
                Xd = degrade(Xte01, ax, lv, rng)
                lg = logits_of(model, Xd, backbone)
                a, er, ce = metrics(lg, Yte, 1.0)
                rec["axes"][ax][str(lv)] = (a, er, ce)
        for cname, (Xc, Yc) in D["corrupt"].items():
            Xc01 = Xc.astype(np.float32) / 255.0
            if EVAL_SUB and EVAL_SUB < len(Xc01):
                kk = np.random.RandomState(9).choice(len(Xc01), EVAL_SUB, replace=False)
                Xc01, Yc = Xc01[kk], Yc[kk]
            lg = logits_of(model, Xc01, backbone)
            a, er, _ = metrics(lg, Yc, 1.0); _, eT, ce = metrics(lg, Yc, rec["T"])
            rec["corrupt"][cname] = (a, er, eT, ce)
        recs.append(rec)
        print(f"  seed {seed}: clean acc={a0:.3f} ece={e0raw:.3f}->{e0T:.3f} (T={T:.2f})", flush=True)

    # aggregate across seeds into track_c_depth schema
    def agg_acc(get):
        vals = [get(r) for r in recs]; return [float(np.mean(vals)), ci95(vals)]
    summ = {
        "dataset": name, "backbone": backbone, "seeds": SEEDS, "epochs": EPOCHS[backbone],
        "subsample": SUBSAMPLE, "n_classes": nc, "chance": chance,
        "temperature_mean": float(np.mean([r["T"] for r in recs])),
        "clean_acc": agg_acc(lambda r: r["clean"][0]),
        "clean_ece_raw": float(np.mean([r["clean"][1] for r in recs])),
        "clean_ece_T": float(np.mean([r["clean"][2] for r in recs])),
        "axes": {}, "corruptions": {},
    }
    for ax, levels in AXES.items():
        summ["axes"][ax] = {}
        for lv in levels:
            k = str(lv)
            summ["axes"][ax][k] = {
                "acc": agg_acc(lambda r: r["axes"][ax][k][0]),
                "ece_raw": float(np.mean([r["axes"][ax][k][1] for r in recs])),
                "conf_err": float(np.mean([r["axes"][ax][k][2] for r in recs])),
            }
    for cname in (recs[0]["corrupt"].keys() if recs else []):
        summ["corruptions"][cname] = {
            "acc": agg_acc(lambda r: r["corrupt"][cname][0]),
            "ece_raw": float(np.mean([r["corrupt"][cname][1] for r in recs])),
            "ece_T": float(np.mean([r["corrupt"][cname][2] for r in recs])),
            "conf_err": float(np.mean([r["corrupt"][cname][3] for r in recs])),
        }
    fn = OUT / f"summary_{name}_{backbone}.json"
    fn.write_text(json.dumps(summ, indent=2))
    print(f"  wrote {fn}  (clean acc {summ['clean_acc'][0]:.3f}, chance {chance:.3f})", flush=True)
    return summ


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); done = []
    for name in DATASETS:
        for bb in BACKBONES:
            try:
                run(name, bb); done.append(f"{name}/{bb}")
            except Exception as e:
                print(f"!! {name}/{bb} FAILED: {type(e).__name__}: {e}", flush=True)
    print(f"\nDONE in {(time.time()-t0)/60:.1f} min: {done}")
    print("Download summary_*.json from /kaggle/working and send them back.")


if __name__ == "__main__":
    main()
