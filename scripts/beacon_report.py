"""
Aggregate the BeaconTrackingEnv sweep into the optimality-gap table + a figure.

Reads results/results.csv (the merged sweep), computes each architecture's
win-rate and mean steps per intensity, runs the Bayes-optimal ceiling
(scripts/optimal_filter.py) at the same intensities, and reports the
**optimality gap** (ceiling_win - agent_win). Writes a Markdown table + a
degradation-curve figure.

    python scripts/beacon_report.py --mechanism noise
"""

from __future__ import annotations
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimal_filter import eval_ceiling  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGENTS = [("mlp", "MLP (no memory)"),
          ("stack4", "Frame-stack k=4"),
          ("lstm", "LSTM (recurrent)")]


def load_agent_stats(results_csv):
    """-> {(agent, intensity): {'win':float,'steps':float,'win_sd':float}} pooling seeds,
    with the per-seed spread for a crude CI."""
    rows = defaultdict(list)          # (agent,intensity) -> list of (win, steps, seed)
    with open(results_csv, newline="") as f:
        for r in csv.DictReader(f):
            inten = float(r["static_level"])
            rows[(r["agent"], inten)].append(
                (int(r["win"]), float(r["steps"]), int(r["train_seed"])))
    stats = {}
    for key, recs in rows.items():
        wins = np.array([w for w, _, _ in recs])
        steps = np.array([s for _, s, _ in recs])
        seeds = sorted(set(s for _, _, s in recs))
        per_seed = [np.mean([w for w, _, sd in recs if sd == s]) for s in seeds]
        stats[key] = {
            "win": float(wins.mean()),
            "steps": float(steps.mean()),
            "win_sd": float(np.std(per_seed)) if len(per_seed) > 1 else 0.0,
        }
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mechanism", default="noise")
    p.add_argument("--results", default=os.path.join(ROOT, "results", "results.csv"))
    p.add_argument("--ceiling-episodes", type=int, default=200)
    args = p.parse_args()

    stats = load_agent_stats(args.results)
    intensities = sorted({inten for (_, inten) in stats})

    # Bayes-optimal ceiling at each intensity.
    ceiling = {}
    for inten in intensities:
        ceiling[inten] = eval_ceiling(args.mechanism, inten, args.ceiling_episodes)

    # ── Table ────────────────────────────────────────────────────────────────
    lines = []
    lines.append(f"## Optimality gap — mechanism = {args.mechanism}\n")
    lines.append("Win-rate (mean over seeds) and mean steps-to-target per agent, "
                 "the Bayes-optimal ceiling, and each agent's gap below it.\n")
    hdr = "| intensity | MLP win | stack4 win | LSTM win | **optimal** | "\
          "gap MLP | gap stack4 | gap LSTM |"
    sep = "|" + "---|" * 9
    lines.append(hdr)
    lines.append(sep)
    for inten in intensities:
        cw = ceiling[inten]["win"]
        mlp = stats[("mlp", inten)]["win"]
        st4 = stats[("stack4", inten)]["win"]
        lstm = stats[("lstm", inten)]["win"]
        lines.append(
            f"| {inten:g} | {mlp:.2f} | {st4:.2f} | {lstm:.2f} | **{cw:.2f}** | "
            f"{cw-mlp:+.2f} | {cw-st4:+.2f} | {cw-lstm:+.2f} |")
    table = "\n".join(lines)

    # steps table
    steps_lines = ["\n### Mean steps-to-target (lower = more efficient)\n",
                   "| intensity | MLP | stack4 | LSTM | optimal |", "|" + "---|" * 5]
    for inten in intensities:
        steps_lines.append(
            f"| {inten:g} | {stats[('mlp',inten)]['steps']:.1f} | "
            f"{stats[('stack4',inten)]['steps']:.1f} | "
            f"{stats[('lstm',inten)]['steps']:.1f} | {ceiling[inten]['mean_steps']:.1f} |")
    steps_table = "\n".join(steps_lines)

    print(table)
    print(steps_table)

    # ── Figure: win-rate vs intensity ─────────────────────────────────────────
    fig_dir = os.path.join(ROOT, "results", "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    xs = intensities
    for agent, label in AGENTS:
        ys = [stats[(agent, i)]["win"] for i in xs]
        es = [stats[(agent, i)]["win_sd"] for i in xs]
        plt.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=label)
    plt.plot(xs, [ceiling[i]["win"] for i in xs], "k--", marker="s",
             label="Bayes-optimal ceiling")
    plt.xlabel(f"{args.mechanism} intensity")
    plt.ylabel("win-rate")
    plt.title(f"BeaconTrackingEnv — win-rate vs {args.mechanism} intensity "
              f"(memory axis vs optimal)")
    plt.ylim(-0.02, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    fig_path = os.path.join(fig_dir, f"beacon_{args.mechanism}_winrate.png")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=130)
    print(f"\nsaved figure -> {fig_path}")

    # ── Findings note ──────────────────────────────────────────────────────────
    note_path = os.path.join(ROOT, f"results/beacon_{args.mechanism}_findings.md")
    with open(note_path, "w") as f:
        f.write(table + "\n" + steps_table + "\n")
        f.write(f"\n![win-rate](figures/beacon_{args.mechanism}_winrate.png)\n")
    print(f"saved note   -> {note_path}")


if __name__ == "__main__":
    main()
