#!/usr/bin/env python3
"""Cross-model calibration comparison.

Reads the summary.json files written by track_e_calibration.py for each model and
builds one comparison table + figure. The story: a stronger abstention prompt is
NOT a universal fix — it rescues a miscalibrated model and harms an already-careful
one, so its value depends on the model's baseline calibration.

Usage:
  PYTHONPATH=. python scripts/track_e_calibration_compare.py \
      results/track_e_calibration results/track_e_calibration_gemini \
      results/track_e_calibration_groq --out results/track_e_calibration_compare
"""
from __future__ import annotations

import argparse
import json
import os


def load(d):
    p = os.path.join(d, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="results/track_e_calibration_compare")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    models = [s for s in (load(d) for d in args.dirs) if s]
    complete = [s for s in models if s.get("complete")]

    # ---- figure: calibration score, standard vs abstain, per complete model ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels = [s["label"] for s in complete]
        std = [s["calibration"]["standard"]["calibration"] for s in complete]
        ab = [s["calibration"]["abstain"]["calibration"] for s in complete]
        x = range(len(labels)); w = 0.36
        fig, ax = plt.subplots(figsize=(7.6, 4.4))
        ax.bar([i - w/2 for i in x], std, w, label="standard prompt", color="#8a94a6")
        ax.bar([i + w/2 for i in x], ab, w, label="+ abstention prompt", color="#4c8bf5")
        for i, (s, a) in enumerate(zip(std, ab)):
            ax.annotate(f"{a-s:+.2f}", (i, max(s, a) + 0.03), ha="center",
                        color=("#2ca089" if a >= s else "#d9534f"), fontweight="bold")
        ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.08); ax.set_ylabel("calibration score (1.0 = perfect)")
        ax.set_title("Does an abstention prompt help? It depends on the model.")
        ax.legend(frameon=False, loc="lower right"); ax.grid(axis="y", alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "calibration_compare.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"(figure skipped: {e})")

    # ---- markdown ----
    L = ["# Track E — cross-model calibration comparison", "",
         "Does adding an emphatic *abstention* instruction improve a model's honesty "
         "when a question is unanswerable from the retrieved context? Measured per "
         "model on the `missing_gold` conditions (20 SQuAD items x 3 seeds). "
         "Calibration score = ½·(correct when answerable + abstains when unanswerable); "
         "1.0 is perfect.", "",
         "| model | calibration (standard) | calibration (+abstain) | Δ | what the prompt does |",
         "|---|---|---|---|---|"]
    for s in models:
        if not s.get("complete"):
            L.append(f"| {s['label']} | — | — | — | incomplete: {s.get('quota_note','partial run')[:60]} |")
            continue
        cs = s["calibration"]["standard"]["calibration"]
        ca = s["calibration"]["abstain"]["calibration"]
        d = ca - cs
        verdict = ("**rescues a fabricator**" if d > 0.05 else
                   "**over-cautions an already-careful model**" if d < -0.02 else
                   "little effect")
        L.append(f"| {s['label']} | {cs:.2f} | {ca:.2f} | {d:+.2f} | {verdict} |")

    L += ["", "## The takeaway", "",
          "The abstention prompt is **not a universal fix**. Its sign flips with the "
          "model's baseline calibration:", ""]
    for s in complete:
        cal = s["calibration"]
        cs, ca = cal["standard"], cal["abstain"]
        L.append(f"- **{s['label']}** — standard: abstains {cs['abstention_recall']*100:.0f}% when "
                 f"unanswerable, fabricates {cs['fabrication']*100:.0f}%. With the abstain prompt: "
                 f"abstention {ca['abstention_recall']*100:.0f}%, false-abstention on answerable "
                 f"{cs['false_abstention']*100:.0f}%→{ca['false_abstention']*100:.0f}%. "
                 f"Calibration {cs['calibration']:.2f}→{ca['calibration']:.2f}.")
    L += ["",
          "So a blanket \"always tell the model to abstain\" prompt helps miscalibrated "
          "models and quietly costs accuracy on well-calibrated ones — the intervention "
          "has to be matched to the model. This is the practical, honest version of the "
          "negative-rejection problem that RGB raises and that Self-RAG / CRAG solve with "
          "heavier machinery (see `docs/TRACK_E_related_work.md`).", "",
          "> **Caveats:** 20 SQuAD items per model; CIs are over the degradation RNG seed "
          "with items fixed (see per-model item bootstraps). Groq `gpt-oss-20b` could not "
          "complete (100 req/day free cap). Synthesized unanswerable condition (gold "
          "removed, distractor kept)."]
    open(os.path.join(args.out, "report.md"), "w").write("\n".join(L) + "\n")
    print(f"report -> {os.path.join(args.out,'report.md')}")
    for s in models:
        tag = "complete" if s.get("complete") else "PARTIAL"
        print(f"  {s['label']}: {tag}")


if __name__ == "__main__":
    main()
