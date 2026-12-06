"""
Zahramun — per-(agent, degradation-level) aggregate table from results/results.csv.

Seed is the unit of analysis: for each (agent, level, train_seed) we take the mean
over that run's eval episodes, then report mean ± 95% CI across seeds. Emits a
Markdown table (stdout, and --out to a file) for pasting into RESULTS.md, and prints
the H1/H2 reading (MLP-vs-LSTM gap per level, and the collapse band).

Usage:
  python scripts/aggregate_table.py
  python scripts/aggregate_table.py --csv results/results.csv --out results/table.md
"""
from __future__ import annotations
import argparse, csv, math, os
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGENT_ORDER = ["mlp", "stack4", "lstm"]
METRICS = ["win", "artifact", "guardian", "ep_return", "revisit"]


def _f(v):
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def per_seed_then_across(rows, agent, level, metric):
    """Return (mean, ci95, n_seeds) aggregating per-seed means first."""
    per_seed = defaultdict(list)
    for r in rows:
        if r["agent"] != agent:
            continue
        if _f(r["static_level"]) != level:
            continue
        v = _f(r[metric])
        if v is not None:
            per_seed[r["train_seed"]].append(v)
    seed_means = np.array([np.mean(v) for v in per_seed.values()], dtype=float)
    if seed_means.size == 0:
        return None, None, 0
    m = float(seed_means.mean())
    n = seed_means.size
    ci = 1.96 * float(seed_means.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return m, ci, n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=os.path.join(ROOT, "results", "results.csv"))
    p.add_argument("--out", default=os.path.join(ROOT, "results", "table.md"))
    args = p.parse_args()
    if not os.path.exists(args.csv):
        raise SystemExit(f"No results CSV at {args.csv} — run the sweep first.")
    rows = load(args.csv)
    if not rows:
        raise SystemExit("results.csv is empty.")

    agents = [a for a in AGENT_ORDER if any(r["agent"] == a for r in rows)]
    agents += sorted({r["agent"] for r in rows} - set(agents))
    levels = sorted({_f(r["static_level"]) for r in rows if _f(r["static_level"]) is not None},
                    reverse=True)  # 90 (easy) → 15 (hard)

    lines = []
    lines.append(f"Degradation axis: static memory-stability level "
                 f"(higher = less degradation). Levels: {', '.join(f'{l:g}' for l in levels)}.")
    lines.append("")
    # One block per metric
    for metric in METRICS:
        lines.append(f"### {metric}")
        header = "| agent | " + " | ".join(f"stab {l:g}" for l in levels) + " |"
        sep = "|" + "---|" * (len(levels) + 1)
        lines.append(header); lines.append(sep)
        for agent in agents:
            cells = []
            for lv in levels:
                m, ci, n = per_seed_then_across(rows, agent, lv, metric)
                if m is None:
                    cells.append("—")
                elif metric in ("win", "artifact", "guardian"):
                    cells.append(f"{m:.2f} ± {ci:.2f}")
                else:
                    cells.append(f"{m:.1f} ± {ci:.1f}")
            lines.append(f"| {agent} | " + " | ".join(cells) + " |")
        lines.append("")

    # H1/H2 reading on win-rate
    lines.append("### H1 / H2 reading (win rate)")
    mlp_name = "mlp" if "mlp" in agents else agents[0]
    mem_names = [a for a in agents if a != mlp_name]
    for lv in levels:
        mlp_m, _, _ = per_seed_then_across(rows, mlp_name, lv, "win")
        frag = [f"stab {lv:g}: {mlp_name}={mlp_m:.2f}" if mlp_m is not None else f"stab {lv:g}: {mlp_name}=—"]
        for mem in mem_names:
            mm, _, _ = per_seed_then_across(rows, mem, lv, "win")
            if mm is not None and mlp_m is not None:
                frag.append(f"{mem}={mm:.2f} (Δ{mm - mlp_m:+.2f})")
            elif mm is not None:
                frag.append(f"{mem}={mm:.2f}")
        lines.append("- " + "; ".join(frag))
    lines.append("")
    lines.append("H1 supported if a memory agent's win-rate falls more slowly than "
                 f"{mlp_name}'s as stability drops. H2 collapse band = the level(s) where "
                 "even the memory agents drop toward zero.")

    out = "\n".join(lines)
    print(out)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(out + "\n")
    print(f"\n[wrote {args.out}]")


if __name__ == "__main__":
    main()
