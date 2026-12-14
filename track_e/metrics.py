"""Metrics — accuracy, abstention/error, and seed-level confidence intervals.

CI discipline is carried over from Track B: every reported number is a mean over
seeds with a 95% normal-approx interval.
"""
from __future__ import annotations

import math
import re
import string
from statistics import mean, pstdev

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize(s: str) -> str:
    s = (s or "").lower().strip()
    s = s.translate(_PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return 1.0 if normalize(pred) == normalize(gold) else 0.0


def ci95(values) -> tuple[float, float]:
    """Return (mean, half_width) for a 95% normal-approx interval over seeds."""
    vals = list(values)
    if not vals:
        return 0.0, 0.0
    m = mean(vals)
    if len(vals) < 2:
        return m, 0.0
    sd = pstdev(vals)
    half = 1.96 * sd / math.sqrt(len(vals))
    return m, half


def aggregate(records, keys=("acc", "abstain", "error")):
    """Collapse per-seed records to mean±CI, grouped by (knob, level).

    `records` is a list of dicts each holding knob, level, seed and the metric
    keys. Returns {(knob, level): {metric: (mean, half), 'n_seeds': int}}.
    """
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        groups.setdefault((r["knob"], r["level"]), []).append(r)
    out = {}
    for g, rs in groups.items():
        agg = {"n_seeds": len(rs)}
        for k in keys:
            agg[k] = ci95(r[k] for r in rs)
        out[g] = agg
    return out
