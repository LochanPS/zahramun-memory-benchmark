#!/usr/bin/env python3
"""Shared reliability metrics for the cross-modal study (Tracks B / E / C).

The whole project rests on one idea applied across modalities: measure performance
against a principled ceiling, and measure whether *confidence* stays trustworthy as the
input degrades. These helpers are the common vocabulary -- identical definitions used in
every track so the cross-modal synthesis (Phase C) is apples-to-apples.

NumPy only. Pure functions. Self-test: `python scripts/reliability_common.py`.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "ci95", "bootstrap_ci", "expected_calibration_error", "confident_error_rate",
    "risk_coverage", "selective_accuracy", "normalize_severity", "normalize_performance",
]


# --- seed-level CI -----------------------------------------------------------
def ci95(vals):
    """Mean and 95% half-width (normal approx) over a small sample (e.g. seeds)."""
    v = np.asarray(vals, dtype=np.float64)
    if v.size < 2:
        return (float(v.mean()) if v.size else float("nan"), 0.0)
    se = v.std(ddof=1) / np.sqrt(v.size)
    return (float(v.mean()), float(1.96 * se))


# --- item/episode bootstrap --------------------------------------------------
def bootstrap_ci(values, statistic=np.mean, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for a statistic over items. Returns (point, lo, hi)."""
    v = np.asarray(values, dtype=np.float64)
    rs = np.random.RandomState(seed)
    n = len(v)
    if n == 0:
        return (float("nan"),) * 3
    boots = np.empty(n_boot)
    for b in range(n_boot):
        boots[b] = statistic(v[rs.randint(0, n, n)])
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return (float(statistic(v)), lo, hi)


# --- calibration -------------------------------------------------------------
def expected_calibration_error(conf, correct, n_bins=15):
    """Confidence-based ECE: sum over bins of |accuracy - confidence| weighted by mass."""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def confident_error_rate(conf, correct, thresh=0.9):
    """Of predictions made at >= thresh confidence, fraction that are wrong.

    The 'confidently blind' rate -- the vision/RAG analog of fabrication.
    """
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    hi = conf >= thresh
    if hi.sum() == 0:
        return 0.0
    return float((~correct[hi]).mean())


# --- selective prediction ----------------------------------------------------
def risk_coverage(conf, correct):
    """Risk-coverage curve by confidence. Returns dict with arrays + AURC.

    coverage[i]   = fraction of items kept (most-confident first)
    risk[i]       = error rate *among those kept* (conditional)        -> AURC
    gen_risk[i]   = errors among kept, normalized by the *total* N     -> AUGRC
    aurc          = area under risk-coverage (lower is better: confidence ranks errors well)
    augrc         = area under the generalized risk-coverage curve (Traub et al.,
                    arXiv:2407.01032): the generalized risk weights each error by its
                    coverage, which avoids AURC's known small-coverage instability and
                    is the recommended selective-classification metric under shift.
    """
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    order = np.argsort(-conf)
    c = correct[order]
    n = len(c)
    coverage = np.arange(1, n + 1) / n
    risk = np.cumsum(1.0 - c) / np.arange(1, n + 1)
    gen_risk = np.cumsum(1.0 - c) / n
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    aurc = float(_trapz(risk, coverage))
    augrc = float(_trapz(gen_risk, coverage))
    return {"coverage": coverage, "risk": risk, "gen_risk": gen_risk,
            "aurc": aurc, "augrc": augrc}


def selective_accuracy(conf, correct, coverage=0.8):
    """Accuracy if the model abstains on its least-confident (1-coverage) fraction."""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    order = np.argsort(-conf)
    k = max(1, int(round(coverage * len(order))))
    return float(correct[order][:k].mean())


# --- cross-modal normalization (Phase C) -------------------------------------
def normalize_severity(levels):
    """Map a track's ordered degradation levels to [0,1] severity for a shared x-axis."""
    lv = np.asarray(levels, dtype=np.float64)
    if lv.max() == lv.min():
        return np.zeros_like(lv)
    return (lv - lv.min()) / (lv.max() - lv.min())


def normalize_performance(scores, ceiling=None, floor=None):
    """Map performance to [0,1] of the (ceiling - floor) band so tracks are comparable.

    ceiling defaults to the best observed score, floor to 0 (or chance if given).
    """
    s = np.asarray(scores, dtype=np.float64)
    hi = float(s.max()) if ceiling is None else float(ceiling)
    lo = 0.0 if floor is None else float(floor)
    if hi == lo:
        return np.zeros_like(s)
    return np.clip((s - lo) / (hi - lo), 0.0, 1.0)


# --- self-test ---------------------------------------------------------------
def _selftest():
    rs = np.random.RandomState(0)
    n = 4000
    # well-calibrated-ish: confidence ~ P(correct)
    conf = rs.uniform(0.5, 1.0, n)
    correct = rs.uniform(0, 1, n) < conf
    ece = expected_calibration_error(conf, correct)
    rc = risk_coverage(conf, correct)
    sa_full = selective_accuracy(conf, correct, 1.0)
    sa_80 = selective_accuracy(conf, correct, 0.8)
    cer = confident_error_rate(conf, correct)
    m, lo, hi = bootstrap_ci(correct.astype(float))
    assert 0 <= ece <= 1
    assert abs(rc["coverage"][-1] - 1.0) < 1e-9
    assert 0 <= rc["augrc"] <= rc["aurc"] + 1e-9, "AUGRC is bounded above by AURC"
    assert sa_80 >= sa_full - 1e-9, "abstaining on low-confidence should not hurt"
    assert lo <= m <= hi
    assert 0 <= cer <= 1
    # normalization
    assert np.allclose(normalize_severity([0, 2, 4, 8]), [0, 0.25, 0.5, 1.0])
    assert np.allclose(normalize_performance([0.5, 1.0], ceiling=1.0, floor=0.0), [0.5, 1.0])
    print("reliability_common self-test OK:",
          f"ECE={ece:.3f} AURC={rc['aurc']:.3f} AUGRC={rc['augrc']:.3f} selacc@1.0={sa_full:.3f} "
          f"selacc@0.8={sa_80:.3f} conf_err={cer:.3f} acc_ci=({lo:.3f},{hi:.3f})")


if __name__ == "__main__":
    _selftest()
