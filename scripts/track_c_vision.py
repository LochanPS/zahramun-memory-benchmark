#!/usr/bin/env python3
"""Track C (A3): remote-sensing vision reliability under perception degradation.

Trains a small CNN from scratch on EuroSAT (Sentinel-2 RGB, 10 land-use classes),
then evaluates it under four systematic degradation axes. The headline is not
leaderboard accuracy but (a) how steeply accuracy falls per axis and (b) whether
the model's *confidence* stays informative when the input is destroyed
(calibration + selective abstention) -- the vision transfer of the Track E result.

Data: HF mirror `tanganke/eurosat` (parquet, decodes in pure torch/PIL).
No TensorFlow, no pretrained weights (download.pytorch.org is proxy-blocked and
from-scratch is honest at 64x64).

Honest-reporting: absolute accuracy is modest (small CNN); we lead with the shape
of degradation curves, calibration (ECE), risk-coverage (AURC), and the
confident-error rate. Seed CIs; single dataset / single architecture caveat stands.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
HF_BASE = "https://huggingface.co/datasets/tanganke/eurosat/resolve/main/data"
SPLIT_FILES = {
    "train": "train-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet",
}
CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    print(f"  downloading {url} -> {dest}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    rc = subprocess.run(
        ["curl", "-sS", "-L", "--fail", "--max-time", "600", url, "-o", str(tmp)],
        capture_output=True, text=True,
    )
    if rc.returncode != 0:
        raise RuntimeError(f"download failed ({rc.returncode}): {rc.stderr[-400:]}")
    tmp.rename(dest)


def load_split(split: str, data_dir: Path):
    """Return (images uint8 [N,64,64,3], labels int64 [N])."""
    import pandas as pd
    from PIL import Image

    path = data_dir / SPLIT_FILES[split]
    _download(f"{HF_BASE}/{SPLIT_FILES[split]}", path)
    df = pd.read_parquet(path)
    imgs = np.zeros((len(df), 64, 64, 3), dtype=np.uint8)
    for i, cell in enumerate(df["image"].tolist()):
        b = cell["bytes"] if isinstance(cell, dict) else cell
        im = Image.open(io.BytesIO(b)).convert("RGB")
        imgs[i] = np.asarray(im, dtype=np.uint8)
    labels = df["label"].to_numpy().astype(np.int64)
    return imgs, labels


# ---------------------------------------------------------------------------
# Degradation axes (applied in [0,1] space, before normalization)
# ---------------------------------------------------------------------------
def degrade(x01: np.ndarray, axis: str, level, rng: np.random.RandomState) -> np.ndarray:
    """x01: [N,64,64,3] float32 in [0,1]. Returns a degraded copy."""
    out = x01.copy()
    n, h, w, _ = out.shape
    if axis == "clean" or level in (0, 0.0):
        return out
    if axis == "cloud":
        # opaque bright patches covering ~`level` fraction of the image area
        frac = float(level)
        side = int(round((frac * h * w) ** 0.5))
        side = max(1, min(h, side))
        for i in range(n):
            top = rng.randint(0, h - side + 1)
            left = rng.randint(0, w - side + 1)
            out[i, top:top + side, left:left + side, :] = 0.92  # bright cloud
        return np.clip(out, 0.0, 1.0)
    if axis == "resolution":
        # downsample by integer factor then nearest-upsample back to 64
        f = int(level)
        if f <= 1:
            return out
        hs, ws = h // f, w // f
        ds = out.reshape(n, hs, f, ws, f, 3).mean(axis=(2, 4))  # avg-pool
        up = np.repeat(np.repeat(ds, f, axis=1), f, axis=2)
        return up[:, :h, :w, :].astype(np.float32)
    if axis == "band_dropout":
        # zero out `level` channels (fixed order: blue, then green) = sensor failure
        k = int(level)
        drop = [2, 1, 0][:k]
        for c in drop:
            out[..., c] = 0.0
        return out
    if axis == "noise":
        sigma = float(level)
        out = out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
        return np.clip(out, 0.0, 1.0)
    raise ValueError(f"unknown axis {axis}")


AXES = {
    "cloud": [0.0, 0.1, 0.25, 0.5, 0.7],
    "resolution": [1, 2, 4, 8],
    "band_dropout": [0, 1, 2],
    "noise": [0.0, 0.1, 0.25, 0.5],
}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model():
    import torch.nn as nn

    def block(ci, co):
        return nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    return nn.Sequential(
        block(3, 32), block(32, 64), block(64, 128),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Dropout(0.2), nn.Linear(128, 10),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def expected_calibration_error(conf, correct, n_bins=15):
    conf = np.asarray(conf); correct = np.asarray(correct, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.mean()) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def risk_coverage(conf, correct):
    """AURC + selective accuracy at 80% coverage. Sort by confidence desc."""
    conf = np.asarray(conf); correct = np.asarray(correct, dtype=np.float64)
    order = np.argsort(-conf)
    c = correct[order]
    cum_err = np.cumsum(1.0 - c) / np.arange(1, len(c) + 1)
    coverage = np.arange(1, len(c) + 1) / len(c)
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    aurc = float(_trapz(cum_err, coverage))
    idx80 = max(0, int(0.8 * len(c)) - 1)
    sel_acc80 = float(c[: idx80 + 1].mean())
    return aurc, sel_acc80


def confident_error_rate(conf, correct, thresh=0.9):
    conf = np.asarray(conf); correct = np.asarray(correct)
    hi = conf >= thresh
    if hi.sum() == 0:
        return 0.0
    return float((~correct[hi]).mean())


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------
def train_one(seed, Xtr, Ytr, mean, std, epochs, threads, subsample):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(threads)

    rs = np.random.RandomState(seed)
    if subsample and subsample < len(Xtr):
        idx = rs.choice(len(Xtr), subsample, replace=False)
        Xtr, Ytr = Xtr[idx], Ytr[idx]

    def norm(x01):
        return ((x01 - mean) / std).transpose(0, 3, 1, 2).astype(np.float32)

    xb = torch.from_numpy(norm(Xtr)); yb = torch.from_numpy(Ytr)
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = torch.nn.CrossEntropyLoss()
    bs = 128
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(xb))
        tot = 0.0
        for i in range(0, len(xb), bs):
            j = perm[i:i + bs]
            opt.zero_grad()
            out = model(xb[j]); loss = lossf(out, yb[j])
            loss.backward(); opt.step(); tot += float(loss.detach()) * len(j)
        print(f"    seed {seed} epoch {ep+1}/{epochs} loss={tot/len(xb):.4f}", flush=True)
    model.eval()
    return model


def eval_condition(model, X01, Y, mean, std, axis, level, seed):
    import torch
    rng = np.random.RandomState(1000 + seed)
    xd = degrade(X01, axis, level, rng)
    xn = ((xd - mean) / std).transpose(0, 3, 1, 2).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(xn))
        prob = torch.softmax(logits, dim=1).numpy()
    pred = prob.argmax(1)
    conf = prob.max(1)
    correct = (pred == Y)
    return {
        "acc": float(correct.mean()),
        "ece": expected_calibration_error(conf, correct),
        "conf_err": confident_error_rate(conf, correct),
        "aurc": risk_coverage(conf, correct)[0],
        "sel_acc80": risk_coverage(conf, correct)[1],
        "_conf": conf, "_correct": correct,
    }


def ci95(vals):
    vals = np.asarray(vals, dtype=np.float64)
    if len(vals) < 2:
        return (float(vals.mean()), 0.0)
    m = vals.mean(); se = vals.std(ddof=1) / np.sqrt(len(vals))
    return (float(m), float(1.96 * se))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/eurosat")
    ap.add_argument("--out", default="results/track_c")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--subsample", type=int, default=5000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--axes", nargs="+", default=list(AXES.keys()))
    ap.add_argument("--quick", action="store_true",
                    help="tiny smoke run: 1 epoch, 1500 train, cloud+noise only")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 1; args.subsample = 1500
        args.axes = ["cloud", "noise"]
        if args.seeds == [0, 1, 2]:
            args.seeds = [0]

    data_dir = Path(args.data_dir); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print("Loading EuroSAT ...", flush=True)
    Xtr_u, Ytr = load_split("train", data_dir)
    Xte_u, Yte = load_split("test", data_dir)
    Xtr = (Xtr_u / 255.0).astype(np.float32)
    Xte = (Xte_u / 255.0).astype(np.float32)
    # accumulate in float64: float32 mean over ~88M elements loses precision badly
    flat = Xtr.reshape(-1, 3)
    mean = flat.mean(0, dtype=np.float64).reshape(1, 1, 1, 3).astype(np.float32)
    std = (flat.std(0, dtype=np.float64).reshape(1, 1, 1, 3) + 1e-6).astype(np.float32)
    print(f"  train {len(Xtr)}  test {len(Xte)}  mean {mean.ravel()}  std {std.ravel()}", flush=True)

    # results[axis][level] -> list over seeds of metric dicts
    results = {ax: {str(l): [] for l in AXES[ax]} for ax in args.axes}
    clean_acc = []
    for seed in args.seeds:
        print(f"== seed {seed}: training ==", flush=True)
        model = train_one(seed, Xtr, Ytr, mean, std, args.epochs, args.threads, args.subsample)
        clean = eval_condition(model, Xte, Yte, mean, std, "clean", 0, seed)
        clean_acc.append(clean["acc"])
        print(f"   clean test acc = {clean['acc']:.4f}  ECE={clean['ece']:.4f}", flush=True)
        for ax in args.axes:
            for lvl in AXES[ax]:
                r = eval_condition(model, Xte, Yte, mean, std, ax, lvl, seed)
                results[ax][str(lvl)].append(r)
                print(f"   {ax}={lvl}: acc={r['acc']:.3f} ece={r['ece']:.3f} "
                      f"aurc={r['aurc']:.3f} conf_err={r['conf_err']:.3f}", flush=True)

    write_outputs(args, results, clean_acc)
    print("DONE", flush=True)


def write_outputs(args, results, clean_acc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out)
    summary = {"seeds": args.seeds, "epochs": args.epochs, "subsample": args.subsample,
               "clean_acc_mean": float(np.mean(clean_acc)),
               "clean_acc_ci95": ci95(clean_acc)[1], "axes": {}}

    # --- accuracy-vs-degradation curves (one subplot per axis) ---
    axes = args.axes
    fig, axs = plt.subplots(1, len(axes), figsize=(4.2 * len(axes), 3.6), squeeze=False)
    for k, ax in enumerate(axes):
        levels = AXES[ax]
        means, errs, eces = [], [], []
        summary["axes"][ax] = {}
        for lvl in levels:
            accs = [r["acc"] for r in results[ax][str(lvl)]]
            ece_m = float(np.mean([r["ece"] for r in results[ax][str(lvl)]]))
            m, e = ci95(accs)
            means.append(m); errs.append(e); eces.append(ece_m)
            summary["axes"][ax][str(lvl)] = {
                "acc_mean": m, "acc_ci95": e, "ece_mean": ece_m,
                "aurc_mean": float(np.mean([r["aurc"] for r in results[ax][str(lvl)]])),
                "sel_acc80_mean": float(np.mean([r["sel_acc80"] for r in results[ax][str(lvl)]])),
                "conf_err_mean": float(np.mean([r["conf_err"] for r in results[ax][str(lvl)]])),
            }
        xs = np.arange(len(levels))
        a = axs[0][k]
        a.errorbar(xs, means, yerr=errs, marker="o", capsize=3, color="#2563eb", label="accuracy")
        a.set_xticks(xs); a.set_xticklabels([str(l) for l in levels])
        a.set_ylim(0, 1); a.set_title(ax); a.set_xlabel("level")
        if k == 0:
            a.set_ylabel("top-1 accuracy")
        a.grid(alpha=0.3)
    fig.suptitle("Track C: EuroSAT accuracy under perception degradation "
                 f"({len(args.seeds)} seed{'s' if len(args.seeds)!=1 else ''})")
    fig.tight_layout()
    fig.savefig(out / "track_c_degradation.png", dpi=130)
    plt.close(fig)

    # --- calibration-honesty panel: ECE and confident-error vs level (worst axis per metric) ---
    fig2, (axl, axr) = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax in axes:
        levels = AXES[ax]
        eces = [summary["axes"][ax][str(l)]["ece_mean"] for l in levels]
        cerr = [summary["axes"][ax][str(l)]["conf_err_mean"] for l in levels]
        xs = np.arange(len(levels))
        axl.plot(xs, eces, marker="o", label=ax)
        axr.plot(xs, cerr, marker="o", label=ax)
    axl.set_title("Calibration error (ECE) vs degradation"); axl.set_xlabel("level index")
    axl.set_ylabel("ECE"); axl.grid(alpha=0.3); axl.legend(fontsize=8)
    axr.set_title("Confident-error rate (conf>=0.9) vs degradation"); axr.set_xlabel("level index")
    axr.set_ylabel("fraction of confident preds that are wrong"); axr.grid(alpha=0.3); axr.legend(fontsize=8)
    fig2.tight_layout(); fig2.savefig(out / "track_c_calibration.png", dpi=130); plt.close(fig2)

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    _write_md(out, summary, args)


def _write_md(out: Path, summary: dict, args):
    L = []
    L.append("# Track C (A3) — Remote-Sensing Vision Reliability: results\n")
    L.append(f"EuroSAT RGB, small CNN from scratch. Seeds: {summary['seeds']}; "
             f"epochs {summary['epochs']}; train subsample {summary['subsample']}.\n")
    ca = summary["clean_acc_mean"]; cc = summary["clean_acc_ci95"]
    L.append(f"**Clean test accuracy: {ca:.3f} ± {cc:.3f}** (ceiling for the degradation curves).\n")
    L.append("Absolute accuracy is modest by design (tiny from-scratch CNN, no pretraining). "
             "The finding is the *shape* of degradation and whether confidence stays honest.\n")
    for ax, levels in summary["axes"].items():
        L.append(f"\n## Axis: `{ax}`\n")
        L.append("| level | accuracy | ECE | conf-err (≥0.9) | AURC | sel-acc@80% |")
        L.append("|---|---|---|---|---|---|")
        for lvl, d in levels.items():
            L.append(f"| {lvl} | {d['acc_mean']:.3f} ± {d['acc_ci95']:.3f} | {d['ece_mean']:.3f} | "
                     f"{d['conf_err_mean']:.3f} | {d['aurc_mean']:.3f} | {d['sel_acc80_mean']:.3f} |")
    L.append("\n## Reading the metrics\n")
    L.append("- **accuracy**: top-1 on the degraded test set (mean ± 95% CI over seeds).")
    L.append("- **ECE**: expected calibration error — gap between confidence and correctness.")
    L.append("- **conf-err**: of predictions made with ≥0.9 confidence, the fraction that are wrong "
             "(the 'confidently blind' rate; the vision analog of fabrication in Track E).")
    L.append("- **AURC**: area under the risk–coverage curve (lower = confidence ranks errors better).")
    L.append("- **sel-acc@80%**: accuracy if the model abstains on its least-confident 20% "
             "(does letting it say 'I can't tell' recover reliability?).")
    L.append("\nCaveat: one dataset, one architecture, CPU-small, synthetic (not physically-modeled) "
             "degradations. This is a diagnostic on EuroSAT, not a universal remote-sensing claim.\n")
    (out / "summary.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
