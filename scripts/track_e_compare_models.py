#!/usr/bin/env python3
"""Build a side-by-side cross-model robustness comparison for Track E.

Reads the per-model results.csv files produced by scripts/track_e_real.py and
emits a single markdown report with, per knob, each model's best-level and
worst-level baseline accuracy plus the drop. This surfaces which degradation
knobs are real failure modes vs. tolerated noise, consistently across models.

Usage:
  python scripts/track_e_compare_models.py \
    --model "Gemini 3.5 Flash-Lite:results/track_e_squad/results.csv" \
    --model "Cohere command-a:results/track_e_squad_cohere/results.csv" \
    --model "Groq gpt-oss-20b:results/track_e_squad_groq/results.csv" \
    --out results/track_e_model_comparison.md
"""
import argparse
import csv
import os
from collections import defaultdict


def load_baseline(path):
    """Return {knob: [(level_float, acc, abstain), ...]} for mitigation==baseline."""
    knobs = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["mitigation"] != "baseline":
                continue
            try:
                lvl = float(row["level"])
            except ValueError:
                lvl = row["level"]
            knobs[row["knob"]].append((lvl, float(row["acc"]), float(row["abstain"])))
    for k in knobs:
        knobs[k].sort(key=lambda t: (t[0] if isinstance(t[0], float) else 0))
    return knobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True,
                    help='"Label:path/to/results.csv" (repeatable)')
    ap.add_argument("--out", default="results/track_e_model_comparison.md")
    args = ap.parse_args()

    models = []  # (label, {knob: [...]})
    for spec in args.model:
        label, path = spec.split(":", 1)
        if not os.path.exists(path):
            print(f"SKIP {label}: {path} not found")
            continue
        models.append((label, load_baseline(path)))

    if not models:
        raise SystemExit("No model result files found.")

    all_knobs = []
    for _, knobs in models:
        for k in knobs:
            if k not in all_knobs:
                all_knobs.append(k)

    lines = []
    lines.append("# Track E — cross-model robustness comparison")
    lines.append("")
    lines.append("Baseline (no mitigation) accuracy per degradation knob, across real LLMs on the "
                 "SQuAD subset. For each knob: **best** = accuracy at the mildest level, **worst** = "
                 "accuracy at the most severe level, **drop** = best − worst (higher drop = the knob is "
                 "a real failure mode for that model).")
    lines.append("")
    lines.append("| knob | " + " | ".join(f"{lbl} best→worst (drop)" for lbl, _ in models) + " |")
    lines.append("|---|" + "|".join("---" for _ in models) + "|")

    for knob in all_knobs:
        cells = []
        for _, knobs in models:
            rows = knobs.get(knob)
            if not rows:
                cells.append("—")
                continue
            accs = [a for _, a, _ in rows]
            best, worst = max(accs), min(accs)
            cells.append(f"{best:.2f} → {worst:.2f} ({best - worst:+.2f})")
        lines.append(f"| {knob} | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("## Abstention under missing_gold")
    lines.append("")
    lines.append("When the gold passage is removed, a well-calibrated model should **abstain** rather "
                 "than fabricate. Abstention rate at the most severe `missing_gold` level:")
    lines.append("")
    lines.append("| model | missing_gold worst-level abstain | worst-level acc |")
    lines.append("|---|---|---|")
    for lbl, knobs in models:
        rows = knobs.get("missing_gold")
        if not rows:
            lines.append(f"| {lbl} | — | — |")
            continue
        worst = min(rows, key=lambda t: t[1])
        lines.append(f"| {lbl} | {worst[2]:.2f} | {worst[1]:.2f} |")

    lines.append("")
    lines.append("## Reading this table")
    lines.append("")
    lines.append("- A **small drop** means the model tolerated that knob (read around the degradation).")
    lines.append("- A **large drop** means the knob is a genuine failure mode worth mitigating.")
    lines.append("- Numbers are **1 seed, small n** (SQuAD subset). Directional, not powered; the `± 0.00` "
                 "in per-model reports are placeholders, not confidence intervals.")
    lines.append("- `contradiction`/`staleness` chunks are **synthesized**, inherent to those knob "
                 "definitions — not a natural distribution.")
    lines.append("")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {args.out}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
