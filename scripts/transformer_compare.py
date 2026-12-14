#!/usr/bin/env python3
"""Four-agent comparison (MLP / frame-stack / LSTM / Transformer) for the two
checkpoint mechanisms, with the Bayes-optimal ceiling. Produces one table +
one figure per mechanism and a combined findings note.

Usage:
    python scripts/transformer_compare.py
"""
import os, sys, csv, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.optimal_filter import eval_ceiling  # noqa: E402

AGENTS = [("mlp", "MLP (no memory)"),
          ("stack4", "Frame-stack k=4"),
          ("lstm", "LSTM (recurrent)"),
          ("xf", "Transformer (16-window)")]
MECHS = [("noise", "noise intensity", "results/results_noise.csv",
          "results/results_noise_xf.csv"),
         ("blackout", "blackout horizon H", "results/results_blackout.csv",
          "results/results_blackout_xf.csv")]


def winmap(path):
    agg = collections.defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            agg[(r["agent"], float(r["static_level"]))].append(float(r["win"]))
    return agg


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    note = ["# Transformer checkpoint — four-agent comparison\n",
            "Win-rate (mean over seeds: MLP/frame-stack 10 on noise+blackout, "
            "LSTM/Transformer 3). MLP/stack4 @150k, LSTM/Transformer "
            "@400k. Bayes-optimal ceiling from the matched filter.\n"]
    for mech, xlabel, base_csv, xf_csv in MECHS:
        b = winmap(os.path.join(ROOT, base_csv))
        x = winmap(os.path.join(ROOT, xf_csv))
        merged = dict(b); merged.update(x)
        levels = sorted({k[1] for k in merged})
        ceil = {l: eval_ceiling(mech, l, episodes=200)["win"] for l in levels}

        note.append(f"\n## {mech}\n")
        hdr = "| level | " + " | ".join(lbl for _, lbl in AGENTS) + " | **optimal** |"
        note.append(hdr)
        note.append("|" + "---|" * (len(AGENTS) + 2))
        for l in levels:
            cells = []
            for key, _ in AGENTS:
                src = x if key == "xf" else b
                cells.append(f"{mean(src.get((key, l), [])):.2f}")
            note.append(f"| {l:g} | " + " | ".join(cells) + f" | **{ceil[l]:.2f}** |")

        # figure
        plt.figure(figsize=(6.4, 4.2))
        for key, lbl in AGENTS:
            src = x if key == "xf" else b
            ys = [mean(src.get((key, l), [])) for l in levels]
            plt.plot(levels, ys, marker="o", label=lbl)
        plt.plot(levels, [ceil[l] for l in levels], "k--", label="Bayes-optimal")
        plt.xlabel(xlabel); plt.ylabel("win-rate"); plt.ylim(-0.02, 1.05)
        plt.title(f"Memory axis vs optimal — {mech}")
        plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
        fig = os.path.join(ROOT, f"results/figures/beacon_{mech}_4agent.png")
        plt.savefig(fig, dpi=130); plt.close()
        print("saved", fig)

    out = os.path.join(ROOT, "results/beacon_transformer_findings.md")
    with open(out, "w") as f:
        f.write("\n".join(note) + "\n")
    print("saved", out)
    print("\n".join(note))


if __name__ == "__main__":
    main()
