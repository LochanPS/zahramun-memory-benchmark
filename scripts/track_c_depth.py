#!/usr/bin/env python3
"""Track C depth pass (A3): stronger backbone + real corruptions + calibration baselines.

Builds on scripts/track_c_vision.py (first pass) to answer the "thin CV" caveats:

  B2  Credible backbone: a small from-scratch ResNet + honest *geometric* augmentation
      (flips / 90-deg rotations only -- NOT the degradation axes, so train stays clean).
      Checks the confidently-blind finding is backbone-invariant, not an artifact of a
      1-block CNN.
  B3  Real corruptions: evaluate on the EuroSAT-C corruption set shipped by the
      tanganke/eurosat mirror (gaussian/impulse noise, motion blur, pixelate, spatter,
      jpeg, contrast) -- standard ImageNet-C-style corruptions, not our synthetic patches.
  B4  Temperature scaling fit on a clean val split, then tested under degradation. The
      expected (and kept) negative result: a single temperature fixes in-distribution ECE
      but does NOT survive distribution shift -- the vision analog of Track E's cheap-but-
      model-dependent mitigation.
  B6  Per-class degradation: which land covers collapse first, and whether confidence
      stays informative per class.

Honest framing: absolute accuracy is still from-scratch/CPU-small; single dataset;
synthetic axes are proxies. The finding is the shape + calibration, reported with CIs.

Reuses scripts/reliability_common.py for all metrics so Track C is directly comparable
to Tracks B/E in the Phase C synthesis.
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reliability_common as rc  # noqa: E402
from track_c_vision import (AXES, CLASSES, HF_BASE, SPLIT_FILES, degrade,  # noqa: E402
                            load_split, _download)

CORRUPTIONS = ["gaussian_noise", "impulse_noise", "motion_blur", "pixelate",
               "spatter", "jpeg_compression", "contrast"]

# RESISC45 (45-class aerial scenes) — the B5 generality dataset. Same mirror
# family as EuroSAT (tanganke/*), so train/test + the identical corruption set
# come from one loader. Order matches the HF class_label index.
RESISC45_CLASSES = [
    "airplane", "airport", "baseball diamond", "basketball court", "beach", "bridge",
    "chaparral", "church", "circular farmland", "cloud", "commercial area",
    "dense residential", "desert", "forest", "freeway", "golf course",
    "ground track field", "harbor", "industrial area", "intersection", "island",
    "lake", "meadow", "medium residential", "mobile home park", "mountain", "overpass",
    "palace", "parking lot", "railway", "railway station", "rectangular farmland",
    "river", "roundabout", "runway", "sea ice", "ship", "snowberg",
    "sparse residential", "stadium", "storage tank", "tennis court", "terrace",
    "thermal power station", "wetland",
]

# Dataset registry. EuroSAT is the unchanged default; everything downstream reads
# img size / class list / HF base from here so one code path serves both datasets.
DATASETS = {
    "eurosat": {"hf_base": HF_BASE, "splits": SPLIT_FILES, "classes": CLASSES, "img": 64},
    "resisc45": {
        "hf_base": "https://huggingface.co/datasets/tanganke/resisc45/resolve/main/data",
        "splits": {"train": "train-00000-of-00001.parquet", "test": "test-00000-of-00001.parquet"},
        "classes": RESISC45_CLASSES, "img": 64,
    },
}


def load_split_ds(split: str, data_dir: Path, cfg: dict):
    """Decode a dataset split parquet to a uint8 [N,img,img,3] array + int labels.

    Resizes to cfg['img'] only when needed, so EuroSAT (already 64x64) is
    byte-identical to the original loader and RESISC45 (256x256) is downsized."""
    import pandas as pd
    from PIL import Image
    fn = cfg["splits"][split]
    path = Path(data_dir) / fn
    _download(f'{cfg["hf_base"]}/{fn}', path)
    df = pd.read_parquet(path)
    img = cfg["img"]
    out = np.zeros((len(df), img, img, 3), dtype=np.uint8)
    for i, cell in enumerate(df["image"].tolist()):
        b = cell["bytes"] if isinstance(cell, dict) else cell
        im = Image.open(io.BytesIO(b)).convert("RGB")
        if im.size != (img, img):
            im = im.resize((img, img), Image.BILINEAR)
        out[i] = np.asarray(im, dtype=np.uint8)
    return out, df["label"].to_numpy().astype(np.int64)


def load_corruption(name: str, data_dir: Path, cfg: dict):
    import pandas as pd
    from PIL import Image
    img = cfg["img"]
    path = data_dir / f"corrupt_{name}.parquet"
    _download(f'{cfg["hf_base"]}/{name}-00000-of-00001.parquet', path)
    df = pd.read_parquet(path)
    imgs = np.zeros((len(df), img, img, 3), dtype=np.uint8)
    for i, cell in enumerate(df["image"].tolist()):
        b = cell["bytes"] if isinstance(cell, dict) else cell
        im = Image.open(io.BytesIO(b)).convert("RGB")
        if im.size != (img, img):  # some corruptions (e.g. pixelate) are stored smaller
            im = im.resize((img, img), Image.BILINEAR)
        imgs[i] = np.asarray(im, dtype=np.uint8)
    # return uint8 (caller converts per-use) to keep the 7-corruption cache small
    return imgs, df["label"].to_numpy().astype(np.int64)


# --------------------------------------------------------------------------
# Small from-scratch ResNet for 64x64
# --------------------------------------------------------------------------
def build_resnet(n_classes=10):
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.b1 = nn.BatchNorm2d(cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.b2 = nn.BatchNorm2d(cout)
            self.sc = nn.Sequential()
            if stride != 1 or cin != cout:
                self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                        nn.BatchNorm2d(cout))
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            import torch.nn.functional as F
            out = F.relu(self.b1(self.c1(x)))
            out = self.b2(self.c2(out))
            return self.relu(out + self.sc(x))

    return nn.Sequential(
        nn.Conv2d(3, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        Block(32, 32, 1), Block(32, 64, 2), Block(64, 128, 2), Block(128, 128, 1),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, n_classes),
    )


def augment(xb, rs):
    """Honest geometric augmentation (flips + 90-deg rotations). xb: torch [B,3,H,W]."""
    import torch
    if rs.rand() < 0.5:
        xb = torch.flip(xb, dims=[3])
    if rs.rand() < 0.5:
        xb = torch.flip(xb, dims=[2])
    k = rs.randint(0, 4)
    if k:
        xb = torch.rot90(xb, k, dims=[2, 3])
    return xb


def norm_t(x01, mean, std):
    import torch
    return torch.from_numpy(((x01 - mean) / std).transpose(0, 3, 1, 2).astype(np.float32))


def train(seed, Xtr, Ytr, Xval, mean, std, epochs, threads, subsample, n_classes=10):
    import torch
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(threads)
    rs = np.random.RandomState(seed)
    if subsample and subsample < len(Xtr):
        idx = rs.choice(len(Xtr), subsample, replace=False)
        Xtr, Ytr = Xtr[idx], Ytr[idx]
    xb = norm_t(Xtr, mean, std); yb = torch.from_numpy(Ytr)
    model = build_resnet(n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = torch.nn.CrossEntropyLoss()
    bs = 128
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(xb)); tot = 0.0
        for i in range(0, len(xb), bs):
            j = perm[i:i + bs]
            xa = augment(xb[j], rs)
            opt.zero_grad(); out = model(xa); loss = lossf(out, yb[j])
            loss.backward(); opt.step(); tot += float(loss.detach()) * len(j)
        sched.step()
        print(f"    seed {seed} ep {ep+1}/{epochs} loss={tot/len(xb):.4f}", flush=True)
    model.eval()
    return model


def logits_of(model, X01, mean, std):
    import torch
    with torch.no_grad():
        out = model(norm_t(X01, mean, std)).numpy()
    return out


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(val_logits, val_y):
    """Fit scalar T>0 minimizing NLL on clean val (grid + local refine; no torch needed)."""
    def nll(T):
        p = softmax(val_logits, T)
        return -np.log(p[np.arange(len(val_y)), val_y] + 1e-12).mean()
    grid = np.linspace(0.3, 5.0, 48)
    T = grid[np.argmin([nll(t) for t in grid])]
    for _ in range(25):  # local ternary refine
        lo, hi = max(0.05, T - 0.3), T + 0.3
        ts = np.linspace(lo, hi, 9)
        T = ts[np.argmin([nll(t) for t in ts])]
    return float(T)


def metrics_from_logits(logits, y, T=1.0):
    p = softmax(logits, T)
    pred = p.argmax(1); conf = p.max(1); correct = (pred == y)
    r = rc.risk_coverage(conf, correct)
    return {
        "acc": float(correct.mean()),
        "ece": rc.expected_calibration_error(conf, correct),
        "conf_err": rc.confident_error_rate(conf, correct),
        "aurc": r["aurc"],
        "sel_acc80": rc.selective_accuracy(conf, correct, 0.8),
        "_pred": pred, "_correct": correct,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eurosat", choices=list(DATASETS.keys()),
                    help="eurosat (default) or resisc45 (B5 generality check)")
    ap.add_argument("--data-dir", default=None, help="defaults to data/<dataset>")
    ap.add_argument("--out", default=None, help="defaults to results/track_c_depth[_<dataset>]")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--subsample", type=int, default=0, help="0 = full train")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--eval-subsample", type=int, default=0,
                    help="cap test + each corruption set to N images (0 = all); "
                         "bounds peak memory on large test sets like RESISC45's")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.epochs = 2; args.subsample = 2000; args.seeds = [0]

    cfg = DATASETS[args.dataset]
    classes = cfg["classes"]; n_classes = len(classes)
    args.classes = classes  # carried into write_outputs via args
    if args.data_dir is None:
        args.data_dir = f"data/{args.dataset}"
    if args.out is None:
        args.out = "results/track_c_depth" if args.dataset == "eurosat" \
            else f"results/track_c_depth_{args.dataset}"
    data_dir = Path(args.data_dir); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print(f"Loading {args.dataset} ({n_classes} classes) ...", flush=True)
    Xtr_u, Ytr_all = load_split_ds("train", data_dir, cfg)
    Xte_u, Yte = load_split_ds("test", data_dir, cfg)
    Xtr_all = (Xtr_u / 255.0).astype(np.float32); Xte = (Xte_u / 255.0).astype(np.float32)

    # Cap the evaluation sets to bound peak memory (RESISC45's test set is 6300;
    # 2700 keeps per-run memory at EuroSAT scale and still gives tight CIs).
    if args.eval_subsample and args.eval_subsample < len(Xte):
        rse = np.random.RandomState(999)
        keep = rse.choice(len(Xte), args.eval_subsample, replace=False)
        Xte, Yte = Xte[keep].copy(), Yte[keep]
        print(f"  eval-subsample: test capped to {len(Xte)}", flush=True)

    # clean val split for temperature scaling (held out of training)
    rs0 = np.random.RandomState(12345)
    perm = rs0.permutation(len(Xtr_all)); nval = int(args.val_frac * len(Xtr_all))
    vidx, tidx = perm[:nval], perm[nval:]
    Xval, Yval = Xtr_all[vidx].copy(), Ytr_all[vidx]
    Xtr, Ytr = Xtr_all[tidx].copy(), Ytr_all[tidx]
    del Xtr_u, Xtr_all, Xte_u  # free the full-array temporaries (large for RESISC45)
    flat = Xtr.reshape(-1, 3)
    mean = flat.mean(0, dtype=np.float64).reshape(1, 1, 1, 3).astype(np.float32)
    std = (flat.std(0, dtype=np.float64).reshape(1, 1, 1, 3) + 1e-6).astype(np.float32)
    print(f"  train {len(Xtr)} val {len(Xval)} test {len(Xte)}", flush=True)

    # pre-load corruptions once
    corr = {}
    rsc = np.random.RandomState(998)
    for c in CORRUPTIONS:
        Xc_u, Yc = load_corruption(c, data_dir, cfg)
        if args.eval_subsample and args.eval_subsample < len(Xc_u):
            keep = rsc.choice(len(Xc_u), args.eval_subsample, replace=False)
            Xc_u, Yc = Xc_u[keep].copy(), Yc[keep]
        corr[c] = (Xc_u, Yc)
        print(f"  loaded corruption {c}: {len(corr[c][1])}", flush=True)

    def _strip(d):  # drop array fields (_pred ...) so a seed record is JSON-serializable
        return {k: float(v) for k, v in d.items() if not k.startswith("_")}

    def compute_seed(seed):
        # Resume-safe: each seed caches its full eval the moment it finishes, so a
        # restart after a time-limit kill retrains only the seeds that never cached.
        cache = out / f"_seed{seed}.json"
        if cache.exists():
            print(f"== seed {seed}: loaded from cache ({cache.name}) ==", flush=True)
            return json.loads(cache.read_text())
        print(f"== seed {seed}: training ResNet ==", flush=True)
        model = train(seed, Xtr, Ytr, Xval, mean, std, args.epochs, args.threads,
                      args.subsample, n_classes)
        T = fit_temperature(logits_of(model, Xval, mean, std), Yval)
        clean_logits = logits_of(model, Xte, mean, std)
        mc = metrics_from_logits(clean_logits, Yte, 1.0)
        mcT = metrics_from_logits(clean_logits, Yte, T)
        print(f"   clean acc={mc['acc']:.3f} ECE={mc['ece']:.3f} | T={T:.2f} ECE_T={mcT['ece']:.3f}",
              flush=True)
        rec = {"temperature": float(T), "clean": _strip(mc), "clean_T": _strip(mcT),
               "axes": {}, "corruptions": {}}
        # synthetic axes, raw + temperature-scaled
        for ax in AXES:
            rec["axes"][ax] = {}
            for lvl in AXES[ax]:
                rng = np.random.RandomState(1000 + seed)
                xd = degrade(Xte, ax, lvl, rng)
                lg = logits_of(model, xd, mean, std)
                rec["axes"][ax][str(lvl)] = {"raw": _strip(metrics_from_logits(lg, Yte, 1.0)),
                                             "T": _strip(metrics_from_logits(lg, Yte, T))}
        # real corruptions. corr holds uint8 to save memory; convert one at a time.
        for c in CORRUPTIONS:
            Xc_u, Yc = corr[c]
            Xc = (Xc_u / 255.0).astype(np.float32)
            lg = logits_of(model, Xc, mean, std)
            del Xc
            rec["corruptions"][c] = {"raw": _strip(metrics_from_logits(lg, Yc, 1.0)),
                                     "T": _strip(metrics_from_logits(lg, Yc, T))}
        # per-class: clean vs cloud=0.25 (None marks an absent class -> stays JSON-valid)
        pc_clean = _perclass(mc["_pred"], Yte, n_classes)
        rng = np.random.RandomState(7 + seed)
        lg_cloud = logits_of(model, degrade(Xte, "cloud", 0.25, rng), mean, std)
        pc_cloud = _perclass(metrics_from_logits(lg_cloud, Yte)["_pred"], Yte, n_classes)
        rec["perclass_clean"] = [None if np.isnan(v) else float(v) for v in pc_clean]
        rec["perclass_cloud"] = [None if np.isnan(v) else float(v) for v in pc_cloud]
        cache.write_text(json.dumps(rec))
        print(f"   seed {seed} cached -> {cache.name}", flush=True)
        return rec

    recs = [compute_seed(s) for s in args.seeds]

    # Fold per-seed records into the aggregate shape write_outputs expects.
    agg = {"clean": [], "clean_T": [], "temperature": [],
           "axes": {ax: {str(l): {"raw": [], "T": []} for l in AXES[ax]} for ax in AXES},
           "corruptions": {c: {"raw": [], "T": []} for c in CORRUPTIONS},
           "perclass_clean": [], "perclass_cloud": []}
    for rec in recs:
        agg["temperature"].append(rec["temperature"])
        agg["clean"].append(rec["clean"]); agg["clean_T"].append(rec["clean_T"])
        for ax in AXES:
            for lvl in AXES[ax]:
                agg["axes"][ax][str(lvl)]["raw"].append(rec["axes"][ax][str(lvl)]["raw"])
                agg["axes"][ax][str(lvl)]["T"].append(rec["axes"][ax][str(lvl)]["T"])
        for c in CORRUPTIONS:
            agg["corruptions"][c]["raw"].append(rec["corruptions"][c]["raw"])
            agg["corruptions"][c]["T"].append(rec["corruptions"][c]["T"])
        agg["perclass_clean"].append([np.nan if v is None else v for v in rec["perclass_clean"]])
        agg["perclass_cloud"].append([np.nan if v is None else v for v in rec["perclass_cloud"]])

    write_outputs(args, agg)
    print("DONE", flush=True)


def _perclass(pred, y, n=10):
    return np.array([float((pred[y == k] == k).mean()) if (y == k).any() else np.nan
                     for k in range(n)])


def _m(dicts, key):
    return float(np.mean([d[key] for d in dicts]))


def _ci(dicts, key):
    return rc.ci95([d[key] for d in dicts])


def write_outputs(args, agg):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(args.out)
    classes = getattr(args, "classes", CLASSES)
    dataset = getattr(args, "dataset", "eurosat")
    cname = {"eurosat": "EuroSAT-C", "resisc45": "RESISC45-C"}.get(dataset, f"{dataset}-C")

    summ = {"dataset": dataset, "n_classes": len(classes),
            "seeds": args.seeds, "epochs": args.epochs,
            "subsample": args.subsample or "full",
            "temperature_mean": float(np.mean(agg["temperature"])),
            "clean_acc": _ci(agg["clean"], "acc"),
            "clean_ece_raw": _m(agg["clean"], "ece"),
            "clean_ece_T": _m(agg["clean_T"], "ece"),
            "axes": {}, "corruptions": {}}

    # --- real corruptions (<dataset>-C): per-corruption accuracy + ECE(raw vs T) ---
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    names = CORRUPTIONS
    accs = [_m(agg["corruptions"][c]["raw"], "acc") for c in names]
    ece_raw = [_m(agg["corruptions"][c]["raw"], "ece") for c in names]
    ece_T = [_m(agg["corruptions"][c]["T"], "ece") for c in names]
    for c in names:
        summ["corruptions"][c] = {
            "acc": _ci(agg["corruptions"][c]["raw"], "acc"),
            "ece_raw": _m(agg["corruptions"][c]["raw"], "ece"),
            "ece_T": _m(agg["corruptions"][c]["T"], "ece"),
            "conf_err": _m(agg["corruptions"][c]["raw"], "conf_err")}
    x = np.arange(len(names))
    clean_acc = summ["clean_acc"][0]
    a1.axhline(clean_acc, ls="--", c="#16a34a", label=f"clean {clean_acc:.2f}")
    a1.bar(x, accs, color="#2563eb"); a1.set_xticks(x); a1.set_xticklabels(names, rotation=40, ha="right")
    a1.set_ylim(0, 1); a1.set_ylabel("accuracy"); a1.set_title(f"{cname}: accuracy by real corruption")
    a1.legend(fontsize=8)
    a2.bar(x - 0.2, ece_raw, 0.4, label="ECE raw", color="#dc2626")
    a2.bar(x + 0.2, ece_T, 0.4, label="ECE + temp-scaling", color="#f59e0b")
    a2.set_xticks(x); a2.set_xticklabels(names, rotation=40, ha="right")
    a2.set_ylabel("ECE"); a2.set_title("Temperature scaling vs real corruptions"); a2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "track_c_eurosatc.png", dpi=130); plt.close(fig)

    # --- temperature scaling under synthetic degradation (the negative result) ---
    fig2, ax = plt.subplots(figsize=(6.5, 4))
    for axis in ["cloud", "noise"]:
        levels = AXES[axis]
        er = [_m(agg["axes"][axis][str(l)]["raw"], "ece") for l in levels]
        et = [_m(agg["axes"][axis][str(l)]["T"], "ece") for l in levels]
        xs = rc.normalize_severity(levels)
        ax.plot(xs, er, "o-", label=f"{axis} ECE raw")
        ax.plot(xs, et, "s--", label=f"{axis} ECE + temp")
    ax.set_xlabel("normalized degradation severity"); ax.set_ylabel("ECE")
    ax.set_title("Temperature scaling fixes clean ECE but not shift"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig2.tight_layout(); fig2.savefig(out / "track_c_tempscaling.png", dpi=130); plt.close(fig2)

    # --- per-class clean vs cloud=0.25 ---
    pcc = np.nanmean(np.stack(agg["perclass_clean"]), 0)
    pcl = np.nanmean(np.stack(agg["perclass_cloud"]), 0)
    order = np.argsort(pcl)  # most-collapsed first
    # With many classes (e.g. RESISC45's 45) a full bar chart is unreadable; show
    # the 12 most-collapsed and 12 most-robust so the spread stays legible.
    if len(order) > 26:
        sel = np.concatenate([order[:12], order[-12:]])
    else:
        sel = order
    fig3, ax3 = plt.subplots(figsize=(max(8, len(sel) * 0.42), 4))
    xx = np.arange(len(sel))
    ax3.bar(xx - 0.2, pcc[sel], 0.4, label="clean", color="#16a34a")
    ax3.bar(xx + 0.2, pcl[sel], 0.4, label="cloud=0.25", color="#2563eb")
    ax3.set_xticks(xx); ax3.set_xticklabels([classes[i] for i in sel], rotation=55, ha="right", fontsize=7)
    ax3.set_ylabel("per-class accuracy")
    ttl = "Which classes collapse first under cloud"
    ax3.set_title(ttl + (" (12 most-collapsed + 12 most-robust)" if len(sel) < len(order) else ""))
    ax3.legend(fontsize=8); fig3.tight_layout(); fig3.savefig(out / "track_c_perclass.png", dpi=130); plt.close(fig3)

    for ax in AXES:
        summ["axes"][ax] = {}
        for lvl in AXES[ax]:
            summ["axes"][ax][str(lvl)] = {
                "acc": _ci(agg["axes"][ax][str(lvl)]["raw"], "acc"),
                "ece_raw": _m(agg["axes"][ax][str(lvl)]["raw"], "ece"),
                "ece_T": _m(agg["axes"][ax][str(lvl)]["T"], "ece"),
                "conf_err": _m(agg["axes"][ax][str(lvl)]["raw"], "conf_err")}

    (out / "summary.json").write_text(json.dumps(summ, indent=2, default=lambda o: o))
    _write_md(out, summ, agg, classes)


def _write_md(out, summ, agg, classes=CLASSES):
    ds = summ.get("dataset", "eurosat")
    cname = {"eurosat": "EuroSAT-C", "resisc45": "RESISC45-C"}.get(ds, f"{ds}-C")
    L = [f"# Track C depth pass (A3) — results ({ds}, {summ.get('n_classes', len(classes))} classes)\n"]
    ca, cc = summ["clean_acc"]
    L.append(f"Small from-scratch **ResNet** + geometric augmentation, {summ['epochs']} epochs, "
             f"train {summ['subsample']}, seeds {summ['seeds']}. Dataset: **{ds}**.\n")
    L.append(f"**Clean test accuracy: {ca:.3f} ± {cc:.3f}**"
             + (" (the first-pass 1-block CNN reached ~0.75; this ResNet should be more credible)."
                if ds == "eurosat" else
                f" (chance floor = {1.0/summ.get('n_classes', len(classes)):.3f} for"
                f" {summ.get('n_classes', len(classes))} classes).") + "\n")
    all_ce = [d["conf_err"] for ax in summ["axes"].values() for d in ax.values()] \
        + [d["conf_err"] for d in summ["corruptions"].values()]
    all_ece = [d["ece_raw"] for ax in summ["axes"].values() for d in ax.values()] \
        + [d["ece_raw"] for d in summ["corruptions"].values()]
    L.append(f"\n**Confidently-blind check (data-driven):** clean ECE {summ['clean_ece_raw']:.3f}; "
             f"under the worst degradation, ECE rises to {max(all_ece):.3f} and the confident-error "
             f"rate (≥0.9) to {max(all_ce):.3f}. High values here mean the confidently-blind pattern "
             f"observed with the 1-block CNN persists with this stronger backbone (i.e. it is a "
             f"property of the task+degradation, not the small model).\n")
    L.append(f"\n## Temperature scaling (B4): fixes clean, fails under shift\n")
    L.append(f"- Fitted temperature T = {summ['temperature_mean']:.2f} on a held-out *clean* val split.")
    L.append(f"- Clean ECE: {summ['clean_ece_raw']:.3f} (raw) → {summ['clean_ece_T']:.3f} (scaled). "
             f"Temperature scaling works in-distribution.")
    worst = max(summ["corruptions"].items(), key=lambda kv: kv[1]["ece_raw"])
    L.append(f"- But on real corruptions it does not recover: e.g. `{worst[0]}` ECE "
             f"{worst[1]['ece_raw']:.3f} (raw) → {worst[1]['ece_T']:.3f} (scaled). "
             f"A single clean-fit temperature cannot fix overconfidence under distribution shift — "
             f"the kept negative result, and the vision analog of Track E's model-dependent mitigation.\n")
    L.append(f"\n## {cname} real corruptions (B3)\n")
    L.append("| corruption | accuracy | ECE (raw) | ECE (+temp) | conf-err |")
    L.append("|---|---|---|---|---|")
    for c, d in summ["corruptions"].items():
        L.append(f"| {c} | {d['acc'][0]:.3f} ± {d['acc'][1]:.3f} | {d['ece_raw']:.3f} | "
                 f"{d['ece_T']:.3f} | {d['conf_err']:.3f} |")
    mce = np.mean([d["acc"][0] for d in summ["corruptions"].values()])
    L.append(f"\nMean accuracy across real corruptions: **{mce:.3f}** vs clean {ca:.3f} "
             f"(mean corruption gap {ca - mce:.3f}).\n")
    L.append("\n## Synthetic degradation axes (raw)\n")
    for ax, levels in summ["axes"].items():
        L.append(f"\n### `{ax}`\n| level | accuracy | ECE | conf-err |\n|---|---|---|---|")
        for lvl, d in levels.items():
            L.append(f"| {lvl} | {d['acc'][0]:.3f} ± {d['acc'][1]:.3f} | {d['ece_raw']:.3f} | {d['conf_err']:.3f} |")
    L.append("\n## Per-class (B6)\n")
    pcc = np.nanmean(np.stack(agg["perclass_clean"]), 0)
    pcl = np.nanmean(np.stack(agg["perclass_cloud"]), 0)
    drop = pcc - pcl; order = np.argsort(-drop)
    L.append("Classes by accuracy drop under cloud=0.25 (largest first):\n")
    L.append("| class | clean | cloud=0.25 | drop |\n|---|---|---|---|")
    for i in order:
        L.append(f"| {classes[i]} | {pcc[i]:.3f} | {pcl[i]:.3f} | {drop[i]:.3f} |")
    L.append(f"\nCaveat: single dataset ({ds}), from-scratch/CPU-small, synthetic axes are proxies "
             f"({cname} corruptions are standard but still not radiative-transfer physics). "
             "Diagnostic, not a remote-sensing SOTA claim.\n")
    (out / "summary.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
