#!/usr/bin/env python3
"""H5 — recompute Track B optimality-gap ceilings from raw, for reproducibility.

The cross-modal synthesis previously used *hand-curated* Track B numbers transcribed
from results/beacon_SUMMARY.md. This script regenerates them from first sources so
every number in the synthesis is checkable:

  * best-learned-agent win-rate  <- raw sweep CSVs (results/results_<mech>.csv),
    pooled over train/eval seeds, max over architectures at each severity level.
  * Bayes-optimal ceiling        <- scripts/optimal_filter.eval_ceiling (the Kalman /
    particle filter simulated on the known generative model) at the SAME intensity.

Severity is the per-mechanism min-max normalization of the raw static_level (matching
reliability_common.normalize_severity), so the tuples line up with the curated ones.

Writes results/track_b_ceilings.json:
  { "filtering": { mech: [[severity, best_win, ceiling], ...] },
    "meta": { per-level best agent, raw levels, episodes, discrepancy-vs-curated } }

synthesize_reliability.py and crossmodal_law.py load this JSON when present and fall
back to the curated constants otherwise (keeping the curated values as a cross-check).

Usage:
    python scripts/track_b_ceilings.py --episodes 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))          # scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root (for zahramun)
import reliability_common as rc  # noqa: E402
from optimal_filter import eval_ceiling  # noqa: E402

# mechanisms whose signal is corrupted-but-present every step (the "filtering" panel)
FILTERING_MECHS = ["noise", "mask", "drift"]

# Curated values (provenance: results/beacon_SUMMARY.md) kept for cross-check.
CURATED = {
    "noise": [(0.0, 1.00, 1.00), (0.25, 0.99, 1.00), (0.5, 0.90, 0.99),
              (0.75, 0.87, 0.97), (1.0, 0.75, 0.93)],
    "mask":  [(0.0, 1.00, 1.00), (0.29, 1.00, 1.00), (0.59, 0.95, 1.00),
              (0.82, 0.64, 1.00), (1.0, 0.39, 1.00)],
    "drift": [(0.0, 1.00, 0.98), (0.2, 0.96, 0.95), (0.4, 0.69, 0.88),
              (0.67, 0.55, 0.68), (1.0, 0.46, 0.47)],
}


def best_agent_winrates(csv_path: Path):
    """-> (sorted raw levels, {level: (best_agent, best_win, {agent: win})})."""
    df = pd.read_csv(csv_path)
    levels = sorted(float(x) for x in df["static_level"].unique())
    out = {}
    for lv in levels:
        sub = df[df["static_level"] == lv]
        per_agent = {a: float(g["win"].mean()) for a, g in sub.groupby("agent")}
        best_agent = max(per_agent, key=per_agent.get)
        out[lv] = (best_agent, per_agent[best_agent], per_agent)
    return levels, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200,
                    help="ceiling-evaluation episodes per level (beacon_report uses 200)")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/track_b_ceilings.json")
    args = ap.parse_args()
    res = Path(args.results)

    filtering = {}
    meta = {"episodes": args.episodes, "levels_raw": {}, "best_agent": {},
            "per_agent_win": {}, "discrepancy_vs_curated": {}}

    for mech in FILTERING_MECHS:
        csv = res / f"results_{mech}.csv"
        if not csv.exists():
            print(f"[skip] {csv} missing")
            continue
        levels, winrates = best_agent_winrates(csv)
        sev = rc.normalize_severity(levels)
        tuples, curated = [], CURATED.get(mech, [])
        print(f"\n== {mech} ==  (raw levels {levels})")
        print(f"{'sev':>5} {'intensity':>9} {'best_agent':>11} {'best_win':>9} "
              f"{'ceiling':>8} {'frac_opt':>8}  | curated(win/ceil)")
        for i, lv in enumerate(levels):
            best_agent, best_win, per_agent = winrates[lv]
            ceil = eval_ceiling(mech, lv, args.episodes)["win"]
            frac = best_win / ceil if ceil else float("nan")
            tuples.append([round(float(sev[i]), 4), round(best_win, 4), round(ceil, 4)])
            cur = curated[i] if i < len(curated) else (None, None, None)
            print(f"{sev[i]:>5.2f} {lv:>9.2f} {best_agent:>11} {best_win:>9.3f} "
                  f"{ceil:>8.3f} {frac:>8.3f}  | {cur[1]}/{cur[2]}")
            meta["best_agent"].setdefault(mech, []).append(best_agent)
            meta["per_agent_win"].setdefault(mech, []).append(
                {k: round(v, 4) for k, v in per_agent.items()})
        filtering[mech] = tuples
        meta["levels_raw"][mech] = levels
        # discrepancy vs curated: max abs diff on win and ceiling over aligned levels
        if curated and len(curated) == len(tuples):
            dwin = max(abs(tuples[i][1] - curated[i][1]) for i in range(len(tuples)))
            dceil = max(abs(tuples[i][2] - curated[i][2]) for i in range(len(tuples)))
            meta["discrepancy_vs_curated"][mech] = {"max_win_diff": round(dwin, 4),
                                                    "max_ceiling_diff": round(dceil, 4)}

    out = {"filtering": filtering, "curated": CURATED, "meta": meta,
           "note": ("best_win from raw results/results_<mech>.csv (seed-pooled, max over "
                    "agents); ceiling from optimal_filter.eval_ceiling simulated on the "
                    "known generative model; severity = min-max normalized static_level.")}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.out}")
    if meta["discrepancy_vs_curated"]:
        print("Max discrepancy vs curated (win / ceiling):")
        for m, d in meta["discrepancy_vs_curated"].items():
            print(f"  {m}: {d['max_win_diff']:.3f} / {d['max_ceiling_diff']:.3f}")


if __name__ == "__main__":
    main()
