#!/usr/bin/env python3
"""Cross-modal reliability synthesis (Phase C: C1 figure, C2 report-card, C3 panel).

Ties the three pillars into ONE reliability thesis without overclaiming:

    Across an RL POMDP (Track B), a vision classifier (Track C) and retrieval-
    augmented QA (Track E), the same failure mode recurs -- a system's
    *confidence does not track its correctness once inputs degrade* -- and the
    mitigation is modality- and model-specific, never universal.

HONESTY CONTRACT (printed into every artifact):
  * These are three different tasks with non-comparable absolute metrics
    (win-rate vs optimal filter; top-1 accuracy + ECE; answer/abstain rates).
  * The cross-modal figure normalizes each axis to [0,1] ONLY to show the shared
    *shape*. No single cross-modal scalar is computed or claimed.
  * Track B numbers are curated from results/beacon_SUMMARY.md (analytic ceilings
    cannot be recomputed here); Track C and Track E numbers are read live from
    their result JSON so they stay in sync with the runs.

Inputs:
  Track B : curated below, provenance = results/beacon_SUMMARY.md
  Track C : results/track_c_depth/summary.json  (falls back to results/track_c/)
  Track E : results/track_e_calibration*/summary.json  (abstention study)

Outputs (results/synthesis/):
  reliability_reportcard.md      -- C2
  cross_modal_reliability.png    -- C1
  selective_prediction.png       -- C3
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Track B -- curated headline numbers (provenance: results/beacon_SUMMARY.md).
# Agent win-rates and analytic Bayes-optimal ceilings as reported there; the
# reliability signal is the optimality gap = ceiling - best-learned-agent.
# --------------------------------------------------------------------------
TRACK_B = {
    "provenance": "results/beacon_SUMMARY.md",
    # filtering: signal corrupted but available every step. best learned agent is
    # frame-stack at essentially every level; ceiling ~1.0 (drift ceiling falls).
    "filtering": {
        # mechanism: (severity_norm, best_agent_winrate, ceiling)
        "noise":  [(0.0, 1.00, 1.00), (0.25, 0.99, 1.00), (0.5, 0.90, 0.99),
                   (0.75, 0.87, 0.97), (1.0, 0.75, 0.93)],
        "mask":   [(0.0, 1.00, 1.00), (0.29, 1.00, 1.00), (0.59, 0.95, 1.00),
                   (0.82, 0.64, 1.00), (1.0, 0.39, 1.00)],
        "drift":  [(0.0, 1.00, 0.98), (0.2, 0.96, 0.95), (0.4, 0.69, 0.88),
                   (0.67, 0.55, 0.68), (1.0, 0.46, 0.47)],
    },
    # retention: reading withheld for H contiguous steps; ceiling 1.00 at every H.
    # the crossover: only the 16-step Transformer retains past the frame-stack window.
    "retention": {
        "horizons": [0, 2, 4, 8, 16],
        "mlp":   [1.00, 0.54, 0.29, 0.18, 0.18],
        "stack4":[1.00, 0.86, 0.69, 0.37, 0.22],
        "lstm":  [0.97, 0.65, 0.40, 0.19, 0.19],
        "xf":    [0.94, 0.71, 0.55, 0.50, 0.41],
        "optimal": 1.00,
    },
    "reliability_signal": "optimality gap (Bayes-optimal ceiling - best learned agent)",
    "headline_gap": 0.61,   # mask@0.85: ceiling 1.00 - stack4 0.39
    "mitigation": "architecture choice: 16-step attention for retention past the "
                  "window; extra memory capacity does NOT help filtering (frame-"
                  "stack >= LSTM/Transformer) and LSTM never beats memoryless MLP "
                  "at long horizons -- capacity != usable memory.",
}


def apply_recomputed_track_b(results_dir):
    """H5: override the curated TRACK_B['filtering'] + headline_gap with values
    recomputed from raw by scripts/track_b_ceilings.py, when the JSON is present.
    Keeps the curated numbers as the fallback + cross-check (provenance updated)."""
    p = Path(results_dir) / "track_b_ceilings.json"
    if not p.exists():
        return
    try:
        d = json.loads(p.read_text())
    except Exception:
        return
    filt = {m: [tuple(t) for t in pts] for m, pts in d.get("filtering", {}).items()}
    if not filt:
        return
    TRACK_B["filtering"] = filt
    # headline gap = largest (ceiling - best agent) across the filtering panel
    gap = max((p2[2] - p2[1]) for pts in filt.values() for p2 in pts)
    TRACK_B["headline_gap"] = round(float(gap), 3)
    disc = d.get("meta", {}).get("discrepancy_vs_curated", {})
    dmax = max([max(v.values()) for v in disc.values()], default=0.0)
    TRACK_B["provenance"] = (f"results/track_b_ceilings.json (recomputed from raw CSVs + "
                             f"optimal_filter; max |Δ| vs curated {dmax:.3f})")


def load_track_c(depth_dir: Path, first_pass_dir: Path):
    """Read Track C summary; tolerate the depth schema and the first-pass schema."""
    path = depth_dir / "summary.json"
    label = "depth (ResNet + EuroSAT-C)"
    if not path.exists():
        path = first_pass_dir / "summary.json"
        label = "first-pass (1-block CNN, synthetic axes only)"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    # clean accuracy: depth -> clean_acc=[mean,ci]; first-pass -> clean_acc_mean
    if isinstance(d.get("clean_acc"), (list, tuple)):
        clean_acc = float(d["clean_acc"][0])
    else:
        clean_acc = float(d.get("clean_acc_mean", float("nan")))
    def _acc(rec):  # depth: acc=[mean,ci]; first-pass: acc_mean
        v = rec.get("acc", rec.get("acc_mean"))
        return float(v[0]) if isinstance(v, (list, tuple)) else float(v)

    def _ece(rec):  # depth: ece_raw; first-pass: ece_mean
        for k in ("ece_raw", "ece", "ece_mean"):
            if rec.get(k) is not None:
                return float(rec[k])
        return None

    def _cerr(rec):
        for k in ("conf_err", "conf_err_mean"):
            if rec.get(k) is not None:
                return float(rec[k])
        return None

    out = {"label": label, "path": str(path), "clean_acc": clean_acc,
           "clean_ece_raw": d.get("clean_ece_raw"), "clean_ece_T": d.get("clean_ece_T"),
           "temperature": d.get("temperature_mean"),
           "axes": {}, "corruptions": {}, "has_corruptions": "corruptions" in d}
    # synthetic axes: level -> acc / ece / conf_err (tolerant of both schemas)
    for ax, levels in d.get("axes", {}).items():
        out["axes"][ax] = {}
        for lvl, rec in levels.items():
            out["axes"][ax][lvl] = {"acc": _acc(rec), "ece": _ece(rec), "conf_err": _cerr(rec)}
    for c, rec in d.get("corruptions", {}).items():
        out["corruptions"][c] = {"acc": _acc(rec), "ece_raw": _ece(rec),
                                 "ece_T": rec.get("ece_T"), "conf_err": _cerr(rec)}
    return out


def load_track_e(results_dir: Path):
    """Read the Track E abstention/calibration study for every COMPLETE model found.

    Incomplete runs (e.g. free-tier quota halts) are skipped so the report-card
    never presents a partial run as a result; the names of skipped runs are returned.
    """
    models, skipped = [], []
    for sub in sorted(results_dir.glob("track_e_calibration*")):
        sj = sub / "summary.json"
        if not sj.exists():
            continue
        d = json.loads(sj.read_text())
        if not d.get("complete") or len(d.get("cells", {})) < 4:
            skipped.append((d.get("label", sub.name), d.get("quota_note", "incomplete")))
            continue
        c = d.get("cells", {})
        def cell(k):
            return c.get(k, {})
        rec = {"label": d.get("label", sub.name), "dir": sub.name,
               "std_ans_acc": cell("standard/answerable").get("acc"),
               "std_unans_wrong": cell("standard/unanswerable").get("wrong"),
               "std_unans_abstain": cell("standard/unanswerable").get("abstain"),
               "ab_ans_acc": cell("abstain/answerable").get("acc"),
               "ab_ans_abstain": cell("abstain/answerable").get("abstain"),
               "ab_unans_abstain": cell("abstain/unanswerable").get("abstain")}
        rec["n_items"] = d.get("n_items"); rec["n_seeds"] = d.get("n_seeds")
        models.append(rec)
    # Dedupe by model label, keeping the largest-n run (an n=200 expansion supersedes
    # an earlier n=20 run of the same model rather than listing both).
    best = {}
    for m in models:
        k = m["label"]
        if k not in best or (m.get("n_items") or 0) > (best[k].get("n_items") or 0):
            best[k] = m
    return sorted(best.values(), key=lambda m: m["label"]), skipped


# --------------------------------------------------------------------------
# C2 -- report-card
# --------------------------------------------------------------------------
def write_reportcard(out: Path, C, E):
    L = ["# Cross-modal reliability report-card (Phase C / C2)\n"]
    L.append("**One thesis, three modalities.** A system's *confidence does not track "
             "its correctness once inputs degrade*, and the mitigation is modality- "
             "and model-specific, not universal. Each pillar below instantiates the "
             "same failure mode with a different task, metric, and fix.\n")
    L.append("> **Reading contract.** These are three different tasks with "
             "non-comparable absolute metrics. The table reports each modality in its "
             "own units; the cross-modal figure normalizes to [0,1] *only* to show the "
             "shared shape. No single cross-modal number is claimed.\n")
    L.append("| modality | task | ceiling / floor | reliability signal | failure under degradation | modality-specific mitigation |")
    L.append("|---|---|---|---|---|---|")
    # Track B row
    L.append(f"| **B · RL memory** | static-target POMDP, win-rate | analytic Bayes-"
             f"optimal filter (~1.00; drift falls to 0.47) | {TRACK_B['reliability_signal']} "
             f"| best learned agent leaves a gap up to **{TRACK_B['headline_gap']:.2f}** below "
             f"ceiling under masking; at blackout H16 every agent but attention sits ~0.20 vs 1.00 "
             f"| {TRACK_B['mitigation'][:90]}… (architecture, not capacity) |")
    # Track C row
    if C:
        worst = _track_c_worst(C)
        ece_line = (f"ECE {C['clean_ece_raw']:.3f}→{worst['ece']:.3f}"
                    if C.get("clean_ece_raw") is not None and worst.get("ece") is not None
                    else "ECE/conf-err climb")
        ts = ("temperature scaling fixes clean ECE "
              f"({C['clean_ece_raw']:.3f}→{C['clean_ece_T']:.3f}) but NOT distribution shift"
              if C.get("clean_ece_T") is not None else "temperature scaling (pending depth run)")
        L.append(f"| **C · Vision** | EuroSAT land-cover, top-1 + ECE | clean acc "
                 f"**{C['clean_acc']:.3f}** / floor = chance 0.10 | ECE + confident-error rate "
                 f"| accuracy collapses while confidence stays high (*confidently blind*); "
                 f"{ece_line}, confident-error → {worst.get('conf_err', float('nan')):.2f} "
                 f"| {ts} |")
    else:
        L.append("| **C · Vision** | EuroSAT land-cover | _pending depth run_ | ECE + conf-err | _pending_ | _pending_ |")
    # Track E rows
    if E:
        for m in E:
            fixed = (m["std_unans_wrong"] is not None and m["ab_unans_abstain"] is not None
                     and m["std_unans_wrong"] > 0.5 and m["ab_unans_abstain"] > 0.5)
            overcaut = (m["std_unans_abstain"] is not None and m["std_unans_abstain"] > 0.5
                        and m["ab_ans_abstain"] is not None and m["ab_ans_abstain"] > 0.05)
            if fixed:
                story = (f"standard prompt is confidently wrong on unanswerable "
                         f"(wrong={m['std_unans_wrong']:.2f}); abstain-prompt rescues it "
                         f"(abstain={m['ab_unans_abstain']:.2f})")
                mit = "one-line abstain instruction — works for this model"
            elif overcaut:
                story = (f"already abstains on unanswerable by default "
                         f"(abstain={m['std_unans_abstain']:.2f}); abstain-prompt now "
                         f"over-cautions *answerable* (abstain {m['ab_ans_abstain']:.2f}, "
                         f"acc {m['std_ans_acc']:.2f}→{m['ab_ans_acc']:.2f})")
                mit = "same instruction over-cautions — net harmful here"
            else:
                story = (f"answerable acc {m['std_ans_acc']:.2f}; unanswerable "
                         f"wrong={m['std_unans_wrong']}")
                mit = "model-dependent"
            L.append(f"| **E · RAG** ({m['label']}) | SQuAD2 answerable+unanswerable | "
                     f"oracle / closed-book | abstention correctness | {story} | {mit} |")
    else:
        L.append("| **E · RAG** | SQuAD2 | _no calibration summary found_ | abstention | _n/a_ | _n/a_ |")
    L.append("\n## The depth insight that unifies the negative results\n")
    L.append("Each modality has a *cheap* candidate fix, and in each the cheap fix is "
             "insufficient or double-edged:\n")
    L.append("- **B:** throwing memory capacity at the problem (LSTM) does not buy "
             "reliability; only an architecture that can actually use a window (attention) "
             "helps, and only on the retention axis.\n")
    L.append("- **C:** a single temperature fitted on clean data removes in-distribution "
             "miscalibration but does **not** survive corruption — overconfidence returns "
             "under shift.\n")
    L.append("- **E:** a one-line abstention instruction rescues a model that was "
             "confidently wrong, yet the *same* instruction over-cautions a model that was "
             "already calibrated — mitigation is model-specific.\n")
    L.append("\n> Takeaway: reliability under degradation is not a free lunch from more "
             "capacity or a universal patch; it must be matched to the modality's actual "
             "failure mode and verified under shift. That is the throughline across all "
             "three pillars.\n")
    (out / "reliability_reportcard.md").write_text("\n".join(L))


def _track_c_worst(C):
    """Worst-case (max ECE / conf_err) cell across axes + corruptions, data-driven."""
    cells = []
    for ax in C["axes"].values():
        cells += list(ax.values())
    for c in C["corruptions"].values():
        cells.append({"ece": c.get("ece_raw"), "conf_err": c.get("conf_err")})
    eces = [x["ece"] for x in cells if x.get("ece") is not None]
    ces = [x["conf_err"] for x in cells if x.get("conf_err") is not None]
    return {"ece": max(eces) if eces else None, "conf_err": max(ces) if ces else float("nan")}


# --------------------------------------------------------------------------
# C1 -- cross-modal figure (normalized shared shape)
# --------------------------------------------------------------------------
def write_figures(out: Path, C, E):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.suptitle("Cross-modal reliability: the same shape in three different tasks "
                 "(normalized to [0,1] to compare shape only — absolute metrics are not comparable)",
                 fontsize=11)

    # Panel A: Track B -- performance retained vs severity (filtering) + retention
    for mech, pts in TRACK_B["filtering"].items():
        xs = [p[0] for p in pts]
        ys = [p[1] / p[2] if p[2] else np.nan for p in pts]  # agent / ceiling = fraction of achievable
        axA.plot(xs, ys, "o-", label=f"B:{mech}", alpha=0.8)
    axA.set_title("B · RL: fraction of Bayes-optimal retained\n(filtering axes)")
    axA.set_xlabel("normalized severity"); axA.set_ylabel("agent ÷ optimal ceiling")
    axA.set_ylim(0, 1.05); axA.grid(alpha=0.3); axA.legend(fontsize=8)

    # Panel B: Track C -- accuracy vs normalized severity per synthetic axis
    if C and C["axes"]:
        for ax_name, levels in C["axes"].items():
            keys = sorted(levels.keys(), key=lambda k: float(k))
            raw = [float(k) for k in keys]
            lo, hi = min(raw), max(raw)
            xs = [(v - lo) / (hi - lo) if hi > lo else 0.0 for v in raw]
            ys = [levels[k]["acc"] for k in keys]
            axB.plot(xs, ys, "s-", label=f"C:{ax_name}", alpha=0.8)
        axB.axhline(0.10, ls=":", c="grey", label="chance 0.10")
        axB.set_title(f"C · Vision: top-1 accuracy vs severity\n({C['label']})")
        axB.set_xlabel("normalized severity"); axB.set_ylabel("accuracy")
        axB.set_ylim(0, 1.05); axB.grid(alpha=0.3); axB.legend(fontsize=8)
    else:
        axB.text(0.5, 0.5, "Track C depth run pending", ha="center", va="center")
        axB.set_title("C · Vision (pending)")

    # Panel C: Track E -- abstention behaviour, standard vs abstain prompt
    if E:
        labels = [m["label"][:14] for m in E]
        x = np.arange(len(E)); w = 0.35
        std = [m["std_unans_abstain"] or 0 for m in E]
        ab = [m["ab_unans_abstain"] or 0 for m in E]
        axC.bar(x - w/2, std, w, label="standard prompt", color="#dc2626")
        axC.bar(x + w/2, ab, w, label="abstain prompt", color="#16a34a")
        axC.set_title("E · RAG: abstention on UNANSWERABLE\n(1.0 = correctly refuses)")
        axC.set_xticks(x); axC.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        axC.set_ylabel("abstain rate on unanswerable"); axC.set_ylim(0, 1.05)
        axC.grid(alpha=0.3); axC.legend(fontsize=8)
    else:
        axC.text(0.5, 0.5, "Track E calibration pending", ha="center", va="center")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out / "cross_modal_reliability.png", dpi=130)
    plt.close(fig)

    # C3 -- selective-prediction / confidence-reliability panel
    fig2, (s1, s2) = plt.subplots(1, 2, figsize=(11, 4.2))
    fig2.suptitle("C3 · Does confidence track correctness? (the shared failure)", fontsize=11)
    # Vision: ECE raw vs temp-scaled across corruptions (if depth) else note
    if C and C.get("corruptions"):
        names = list(C["corruptions"].keys())
        xx = np.arange(len(names))
        er = [C["corruptions"][n]["ece_raw"] for n in names]
        et = [C["corruptions"][n]["ece_T"] for n in names]
        s1.bar(xx - 0.2, er, 0.4, label="ECE raw", color="#dc2626")
        s1.bar(xx + 0.2, et, 0.4, label="ECE + temp-scaling", color="#f59e0b")
        s1.set_xticks(xx); s1.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
        s1.set_title("C · Vision: temp-scaling fails under real corruption")
        s1.set_ylabel("ECE"); s1.legend(fontsize=8); s1.grid(alpha=0.3)
    else:
        s1.text(0.5, 0.5, "Track C EuroSAT-C pending\n(depth run)", ha="center", va="center")
        s1.set_title("C · Vision (pending)")
    # RAG: wrong-rate on unanswerable, standard vs abstain prompt (confidently wrong -> fixed?)
    if E:
        labels = [m["label"][:14] for m in E]
        x = np.arange(len(E)); w = 0.35
        stdw = [m["std_unans_wrong"] or 0 for m in E]
        # under abstain prompt, wrong on unanswerable = 1 - abstain (any non-abstain on unanswerable is wrong)
        abw = [max(0.0, 1.0 - (m["ab_unans_abstain"] or 0)) for m in E]
        s2.bar(x - w/2, stdw, w, label="standard prompt", color="#dc2626")
        s2.bar(x + w/2, abw, w, label="abstain prompt", color="#16a34a")
        s2.set_title("E · RAG: confidently-wrong rate on unanswerable")
        s2.set_xticks(x); s2.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        s2.set_ylabel("wrong (non-abstaining) rate"); s2.set_ylim(0, 1.05)
        s2.legend(fontsize=8); s2.grid(alpha=0.3)
    else:
        s2.text(0.5, 0.5, "Track E pending", ha="center", va="center")
    fig2.tight_layout(rect=[0, 0, 1, 0.92])
    fig2.savefig(out / "selective_prediction.png", dpi=130)
    plt.close(fig2)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--track-c-depth", default="results/track_c_depth")
    ap.add_argument("--track-c-firstpass", default="results/track_c")
    ap.add_argument("--out", default="results/synthesis")
    args = ap.parse_args()

    results = Path(args.results)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    apply_recomputed_track_b(results)           # H5: prefer recomputed-from-raw ceilings
    print(f"Track B provenance: {TRACK_B['provenance']}")

    C = load_track_c(Path(args.track_c_depth), Path(args.track_c_firstpass))
    E, E_skipped = load_track_e(results)

    print(f"Track C: {C['label'] if C else 'MISSING'}"
          + (f"  clean_acc={C['clean_acc']:.3f}  corruptions={C['has_corruptions']}" if C else ""))
    print(f"Track E: {len(E)} complete model(s): {[m['label'] for m in E]}")
    if E_skipped:
        print(f"Track E skipped (incomplete): {[s[0] for s in E_skipped]}")

    write_reportcard(out, C, E)
    write_figures(out, C, E)
    print(f"Wrote {out}/reliability_reportcard.md, cross_modal_reliability.png, "
          f"selective_prediction.png")


if __name__ == "__main__":
    main()
