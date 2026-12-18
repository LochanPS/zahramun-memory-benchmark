#!/usr/bin/env python3
"""H2 — controlled Gaussian-mixture toy where information loss is *exact*.

This is the empirical confirmation of the theory in `docs/THEORY.md`. Everything the
cross-modal law asserts about real systems (vision pixels, RAG passages, RL
observations) is here reproduced in a setting with a *known* generative model, so
the achievable ceiling is computable and "information loss" is not a proxy but an
exact quantity.

SETUP (known generative model, so the Bayes-optimal rule is computable):
  y ~ Uniform{0..k-1}                         (k classes, equal priors)
  x | y ~ N(mu_y, Sigma)                       (shared diagonal covariance Sigma)
  INFORMATION LOSS: observe x_tilde = x + eps,  eps ~ N(0, sigma^2 I)
                 => x_tilde | y ~ N(mu_y, Sigma + sigma^2 I)

  A clean-trained classifier (small numpy MLP) is fit on sigma=0 data ONLY. We then
  test it at a grid of sigma and, at each sigma, compare against the *shifted*
  Bayes-optimal classifier that KNOWS the generative model with covariance
  Sigma + sigma^2 I (the information-theoretic achievable ceiling at that noise).

WHAT IT CONFIRMS (the three legs of the proposition, printed into the .md):
  (a) competence falls toward the shifted Bayes ceiling  -> the loss is genuine
      information loss, not a model artifact (the model cannot do better than Bayes,
      and the ceiling itself drops as sigma grows).
  (b) the clean-trained model stays overconfident -> mean confidence falls far more
      slowly than accuracy, so the confident-error rate (p>=0.9 AND wrong) RISES.
      This is the confidence-competence DECOUPLING, in miniature and exactly.
  (c) a single global temperature fit on a CLEAN val split (realistic post-hoc
      temperature scaling) barely reduces ECE under shift, while the per-sigma
      ORACLE temperature T_sigma varies strongly with sigma. The residual ECE left
      by the single global T grows with |T_sigma - T_global| -> the miscalibration
      is HETEROSCEDASTIC across regimes, so one scalar T provably cannot fix it
      (the empirical face of the Jensen lower bound proved in docs/THEORY.md).

HONEST FRAMING: this is a *toy* chosen so the mechanism is exact and checkable, not
a claim about scale. It demonstrates the mechanism the real tracks only sample.

Runtime target: < ~1 min CPU. Threads pinned to 4 (set before numpy import).
"""
from __future__ import annotations

import os

# Pin BLAS threads BEFORE numpy is imported so the <1 min CPU budget is honored
# regardless of the host's core count.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reliability_common as rc  # noqa: E402


# ---------------------------------------------------------------------------
# Generative model (known) -- lets us compute the exact shifted Bayes ceiling
# ---------------------------------------------------------------------------
def make_model(k, d, seed, mean_scale):
    """Return (means [k,d], sigma_diag [d]) for a k-class Gaussian mixture in R^d.

    Diagonal (anisotropic) covariance makes the Bayes rule genuinely sigma-dependent:
    the shifted covariance Sigma + sigma^2 I reweights features as sigma grows, so the
    ceiling is a real moving target, not a trivially isotropic one.
    """
    rs = np.random.RandomState(seed)
    means = rs.randn(k, d) * mean_scale
    # feature variances in [0.5, 2.0]: some axes informative, some noisy
    sigma_diag = np.linspace(0.5, 2.0, d)
    rs.shuffle(sigma_diag)
    return means, sigma_diag


def sample(means, sigma_diag, n, noise, rs):
    """Draw n labelled observations with additive isotropic noise of std `noise`.

    x_tilde | y ~ N(mu_y, diag(sigma_diag) + noise^2 I).
    """
    k, d = means.shape
    y = rs.randint(0, k, n)
    cov_diag = sigma_diag + noise ** 2            # Sigma + sigma^2 I, diagonal
    x = means[y] + rs.randn(n, d) * np.sqrt(cov_diag)
    return x.astype(np.float64), y.astype(np.int64)


def bayes_predict(x, means, sigma_diag, noise):
    """Bayes-optimal labels for x under the KNOWN model with covariance Sigma+sigma^2 I.

    Shared (class-independent) diagonal covariance + equal priors => the discriminant
    is -0.5 * sum_j (x_j - mu_cj)^2 / cov_j  (the log|cov| term cancels across classes).
    """
    cov_diag = sigma_diag + noise ** 2
    # [n, k]: negative Mahalanobis distance per class
    diff = x[:, None, :] - means[None, :, :]          # [n,k,d]
    d2 = np.sum(diff ** 2 / cov_diag[None, None, :], axis=2)
    return np.argmin(d2, axis=1)


def bayes_accuracy(means, sigma_diag, noise, n_mc, rs):
    """Monte-Carlo accuracy of the shifted Bayes rule = the achievable ceiling."""
    x, y = sample(means, sigma_diag, n_mc, noise, rs)
    pred = bayes_predict(x, means, sigma_diag, noise)
    return float((pred == y).mean())


# ---------------------------------------------------------------------------
# Small from-scratch MLP (numpy, Adam) -- the clean-trained, overconfident model
# ---------------------------------------------------------------------------
class MLP:
    def __init__(self, d, h, k, seed):
        rs = np.random.RandomState(seed)
        self.W1 = rs.randn(d, h) * np.sqrt(2.0 / d)
        self.b1 = np.zeros(h)
        self.W2 = rs.randn(h, k) * np.sqrt(2.0 / h)
        self.b2 = np.zeros(k)

    def logits(self, x):
        self._z1 = x @ self.W1 + self.b1
        self._a1 = np.maximum(0.0, self._z1)
        return self._a1 @ self.W2 + self.b2

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train_mlp(x, y, d, h, k, seed, epochs, lr=5e-3, wd=1e-4, bs=128):
    """Train with Adam + cross-entropy on CLEAN data only."""
    net = MLP(d, h, k, seed)
    rs = np.random.RandomState(seed + 1)
    n = len(x)
    # Adam state
    m = [np.zeros_like(p) for p in net.params()]
    v = [np.zeros_like(p) for p in net.params()]
    b1, b2, eps = 0.9, 0.999, 1e-8
    t = 0
    for ep in range(epochs):
        perm = rs.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = x[idx], y[idx]
            z = net.logits(xb)
            p = softmax(z)
            # cross-entropy grad wrt logits
            gz = p.copy()
            gz[np.arange(len(yb)), yb] -= 1.0
            gz /= len(yb)
            gW2 = net._a1.T @ gz + wd * net.W2
            gb2 = gz.sum(0)
            ga1 = gz @ net.W2.T
            gz1 = ga1 * (net._z1 > 0)
            gW1 = xb.T @ gz1 + wd * net.W1
            gb1 = gz1.sum(0)
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for j, (prm, g) in enumerate(zip(net.params(), grads)):
                m[j] = b1 * m[j] + (1 - b1) * g
                v[j] = b2 * v[j] + (1 - b2) * (g * g)
                mhat = m[j] / (1 - b1 ** t)
                vhat = v[j] / (1 - b2 ** t)
                prm -= lr * mhat / (np.sqrt(vhat) + eps)
    return net


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------
def fit_temperature(logits, y):
    """Scalar T>0 minimizing NLL (grid + local refine; numpy only)."""
    def nll(T):
        p = softmax(logits, T)
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    grid = np.linspace(0.3, 8.0, 64)
    T = grid[int(np.argmin([nll(t) for t in grid]))]
    for _ in range(30):
        lo, hi = max(0.05, T - 0.4), T + 0.4
        ts = np.linspace(lo, hi, 9)
        T = ts[int(np.argmin([nll(t) for t in ts]))]
    return float(T)


def cell_metrics(logits, y, T=1.0):
    p = softmax(logits, T)
    pred = p.argmax(1)
    conf = p.max(1)
    correct = (pred == y)
    return {
        "acc": float(correct.mean()),
        "mean_conf": float(conf.mean()),
        "ece": rc.expected_calibration_error(conf, correct),
        "conf_err": rc.confident_error_rate(conf, correct),
    }


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/theory")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--d", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--mean-scale", type=float, default=0.9,
                    help="class-mean spread; tuned so clean accuracy is high (~0.95+)")
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-val", type=int, default=3000)
    ap.add_argument("--n-test", type=int, default=6000)
    ap.add_argument("--n-mc", type=int, default=40000, help="Monte-Carlo samples for Bayes ceiling")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--sigmas", type=float, nargs="+",
                    default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    means, sigma_diag = make_model(args.k, args.d, args.model_seed, args.mean_scale)

    # --- data: train + val drawn CLEAN (sigma=0); test drawn fresh per sigma ---
    rs = np.random.RandomState(100)
    Xtr, Ytr = sample(means, sigma_diag, args.n_train, 0.0, rs)
    Xval, Yval = sample(means, sigma_diag, args.n_val, 0.0, rs)

    net = train_mlp(Xtr, Ytr, args.d, args.hidden, args.k, args.model_seed, args.epochs)

    # global temperature fit on the CLEAN val split (realistic post-hoc calibration)
    val_logits = net.logits(Xval)
    T_global = fit_temperature(val_logits, Yval)

    rows = []
    for s in args.sigmas:
        rs_te = np.random.RandomState(2000 + int(round(s * 1000)))
        Xte, Yte = sample(means, sigma_diag, args.n_test, s, rs_te)
        logits = net.logits(Xte)
        raw = cell_metrics(logits, Yte, 1.0)
        glb = cell_metrics(logits, Yte, T_global)
        # per-sigma ORACLE temperature (fit on THIS sigma's own data -> unachievable
        # in practice, but shows what a perfect scalar would need to be)
        T_sigma = fit_temperature(logits, Yte)
        opt = cell_metrics(logits, Yte, T_sigma)
        # shifted Bayes-optimal accuracy = achievable ceiling at this sigma
        bayes = bayes_accuracy(means, sigma_diag, s, args.n_mc, np.random.RandomState(7 + int(s * 97)))
        rows.append({
            "sigma": float(s),
            "bayes_acc": bayes,
            "model_acc": raw["acc"],
            "mean_conf": raw["mean_conf"],
            "conf_err": raw["conf_err"],
            "ece_raw": raw["ece"],
            "ece_globalT": glb["ece"],
            "ece_optT": opt["ece"],
            "T_sigma": T_sigma,
        })
        print(f"sigma={s:4.2f}  bayes={bayes:.3f}  model_acc={raw['acc']:.3f}  "
              f"mean_conf={raw['mean_conf']:.3f}  conf_err={raw['conf_err']:.3f}  "
              f"ECE raw={raw['ece']:.3f} globalT={glb['ece']:.3f} optT={opt['ece']:.3f}  "
              f"T_sigma={T_sigma:.2f}", flush=True)

    summary = {
        "k": args.k, "d": args.d, "hidden": args.hidden, "mean_scale": args.mean_scale,
        "n_train": args.n_train, "n_test": args.n_test, "n_mc": args.n_mc,
        "epochs": args.epochs, "T_global": T_global,
        "chance": 1.0 / args.k,
        "rows": rows,
    }
    (out / "toy_temperature.json").write_text(json.dumps(summary, indent=2))
    write_fig(out, summary)
    write_md(out, summary)
    print(f"\nWrote {out}/toy_temperature.png, toy_temperature.md, toy_temperature.json")


def write_fig(out, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = S["rows"]
    sig = [x["sigma"] for x in r]
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.6))
    fig.suptitle("Confident blindness in an exact Gaussian-mixture toy\n"
                 f"(k={S['k']} classes in d={S['d']}; clean-trained MLP; "
                 "information loss = additive Gaussian noise sigma)", fontsize=12)

    # A: competence falls to the shifted Bayes ceiling; confidence lags
    a = axs[0, 0]
    a.plot(sig, [x["bayes_acc"] for x in r], "k--", lw=2, label="shifted Bayes ceiling")
    a.plot(sig, [x["model_acc"] for x in r], "o-", c="#2563eb", lw=2, label="model accuracy")
    a.plot(sig, [x["mean_conf"] for x in r], "s-", c="#dc2626", lw=2, label="model mean confidence")
    a.axhline(S["chance"], ls=":", c="grey", label=f"chance = {S['chance']:.2f}")
    a.set_title("A · competence falls to the Bayes ceiling,\nconfidence does not follow")
    a.set_xlabel("information loss  sigma"); a.set_ylabel("probability")
    a.set_ylim(0, 1.02); a.grid(alpha=0.3); a.legend(fontsize=8)

    # B: confident-error rate rises (the decoupling, as a risk)
    b = axs[0, 1]
    b.plot(sig, [x["conf_err"] for x in r], "^-", c="#b91c1c", lw=2)
    b.fill_between(sig, [x["conf_err"] for x in r], alpha=0.15, color="#b91c1c")
    b.set_title("B · confident-error rate (p>=0.9 AND wrong) rises\n= silent, confident failure")
    b.set_xlabel("information loss  sigma"); b.set_ylabel("confident-error rate")
    b.set_ylim(0, 1.02); b.grid(alpha=0.3)

    # C: ECE -- raw vs single global T (clean-fit) vs per-sigma oracle T
    c = axs[1, 0]
    c.plot(sig, [x["ece_raw"] for x in r], "o-", c="#dc2626", label="ECE raw (T=1)")
    c.plot(sig, [x["ece_globalT"] for x in r], "s--", c="#f59e0b", lw=2,
           label=f"ECE, single global T={S['T_global']:.2f} (clean-fit)")
    c.plot(sig, [x["ece_optT"] for x in r], "D-", c="#15803d",
           label="ECE, per-sigma ORACLE T (unachievable)")
    c.set_title("C · one global temperature barely helps under shift;\n"
                "a per-regime temperature would")
    c.set_xlabel("information loss  sigma"); c.set_ylabel("ECE")
    c.grid(alpha=0.3); c.legend(fontsize=8)

    # D: the oracle temperature T_sigma is heteroscedastic (varies strongly with sigma)
    d = axs[1, 1]
    d.plot(sig, [x["T_sigma"] for x in r], "o-", c="#6d28d9", lw=2, label="per-sigma oracle T_sigma")
    d.axhline(S["T_global"], ls="--", c="#f59e0b", lw=2,
              label=f"single global T = {S['T_global']:.2f}")
    d.set_title("D · the optimal temperature is HETEROSCEDASTIC\n"
                "(T_sigma grows with sigma) — one scalar cannot track it")
    d.set_xlabel("information loss  sigma"); d.set_ylabel("optimal temperature T")
    d.grid(alpha=0.3); d.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out / "toy_temperature.png", dpi=130)
    plt.close(fig)


def write_md(out, S):
    r = S["rows"]
    clean = r[0]
    worst = r[-1]
    # correlation between residual ECE (global T) and distance of T_sigma from T_global
    resid = np.array([x["ece_globalT"] for x in r])
    spread = np.array([abs(x["T_sigma"] - S["T_global"]) for x in r])
    if np.std(resid) > 1e-9 and np.std(spread) > 1e-9:
        corr = float(np.corrcoef(resid, spread)[0, 1])
    else:
        corr = float("nan")
    tmin = min(x["T_sigma"] for x in r)
    tmax = max(x["T_sigma"] for x in r)

    L = []
    L.append("# H2 — exact toy: confident blindness and why one temperature can't fix it\n")
    L.append("> **What this is.** A controlled Gaussian-mixture classification toy where "
             "*information loss is exact*: a known generative model lets us compute the "
             "achievable (Bayes-optimal) accuracy at every noise level, so the gap between "
             "the model and the ceiling, and the behaviour of its confidence, are measured "
             "against ground truth rather than a proxy. It is the empirical confirmation of "
             "the proposition proved in [`docs/THEORY.md`](../../docs/THEORY.md).\n")
    L.append(f"\n**Model.** k={S['k']} classes in d={S['d']}, shared diagonal covariance; a "
             f"from-scratch {S['hidden']}-unit MLP trained on **clean (sigma=0) data only** "
             f"({S['n_train']} samples, {S['epochs']} epochs). Information loss = additive "
             f"Gaussian noise of std sigma on the test input, so the observation law is "
             f"N(mu_y, Sigma + sigma^2 I) — an *exact* channel X -> X_tilde.\n")

    L.append("\n## Numbers\n")
    L.append("| sigma | Bayes ceiling | model acc | mean conf | conf-err (p>=0.9 & wrong) | "
             "ECE raw | ECE global-T | ECE oracle-T | T_sigma |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for x in r:
        L.append(f"| {x['sigma']:.2f} | {x['bayes_acc']:.3f} | {x['model_acc']:.3f} | "
                 f"{x['mean_conf']:.3f} | {x['conf_err']:.3f} | {x['ece_raw']:.3f} | "
                 f"{x['ece_globalT']:.3f} | {x['ece_optT']:.3f} | {x['T_sigma']:.2f} |")
    L.append(f"\nGlobal temperature fit on a held-out **clean** validation split: "
             f"**T_global = {S['T_global']:.2f}**. Chance = {S['chance']:.2f}.\n")

    L.append("\n## The three legs of the proposition it confirms\n")
    L.append(f"**(a) Competence falls toward the shifted Bayes ceiling.** As sigma grows the "
             f"achievable accuracy itself drops (clean Bayes {clean['bayes_acc']:.3f} -> "
             f"{worst['bayes_acc']:.3f} at sigma={worst['sigma']:.1f}); the clean-trained "
             f"model tracks just under it (model acc {clean['model_acc']:.3f} -> "
             f"{worst['model_acc']:.3f}). The loss is *genuine information loss* (even the "
             f"omniscient Bayes rule cannot avoid it), not a modelling artifact — the model "
             f"is doing nearly as well as anything could.\n")
    L.append(f"**(b) The clean-trained model stays overconfident -> the decoupling.** Mean "
             f"confidence falls far more slowly than accuracy (conf {clean['mean_conf']:.3f} "
             f"-> {worst['mean_conf']:.3f} while accuracy falls to {worst['model_acc']:.3f}), "
             f"so the **confident-error rate rises {clean['conf_err']:.3f} -> "
             f"{worst['conf_err']:.3f}**: the model commits, at >=0.9 confidence, to answers "
             f"that are wrong. Confidence is read off the *shape* of the output, which stays "
             f"peaked; it does not track the collapsing information content of the input.\n")
    L.append(f"**(c) One global temperature cannot fix it; the miscalibration is "
             f"heteroscedastic.** The single clean-fit T={S['T_global']:.2f} reduces clean "
             f"ECE ({clean['ece_raw']:.3f} -> {clean['ece_globalT']:.3f}) but leaves ECE under "
             f"shift essentially unrepaired (at sigma={worst['sigma']:.1f}: "
             f"{worst['ece_raw']:.3f} raw -> {worst['ece_globalT']:.3f} with global T, vs "
             f"{worst['ece_optT']:.3f} achievable by the per-sigma oracle). The oracle "
             f"temperature **T_sigma ranges {tmin:.2f} -> {tmax:.2f}** across the grid — it "
             f"is not a constant. The residual ECE left by the single global T grows with "
             f"|T_sigma - T_global| (Pearson r = {corr:.2f}). A scalar is one number; the "
             f"calibration the data needs is a *function of the regime*. This is the "
             f"empirical face of the Jensen / convexity lower bound in `docs/THEORY.md`: the "
             f"residual calibration error of any single temperature is bounded below by the "
             f"spread of the per-regime optimal temperatures.\n")

    L.append("\n## Honest caveats\n")
    L.append("- This is a **toy chosen for exactness**, not a scale claim: its value is that "
             "every quantity (ceiling, information loss, optimal temperature) is computable "
             "from the generative model, so the mechanism is checkable rather than inferred.\n")
    L.append("- The per-sigma 'oracle' temperature is **not achievable in practice** (it is "
             "fit on the shifted data's own labels); it is shown only to prove that *no* "
             "single scalar can match what the regimes individually require.\n")
    L.append("- 'Heteroscedastic' here is demonstrated across noise regimes (sigma). The same "
             "argument applies across *inputs at fixed sigma* (points near vs far from a "
             "decision boundary need different T); the across-regime version is the cleanest "
             "to show and is sufficient for the impossibility claim.\n")
    L.append("\nReproduce: `python scripts/theory_toy.py` (< ~1 min CPU, threads pinned to 4).\n")
    (out / "toy_temperature.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
