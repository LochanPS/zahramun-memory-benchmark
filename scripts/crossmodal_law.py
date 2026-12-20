#!/usr/bin/env python3
"""Cross-modal reliability LAW on a single shared information-loss axis.

This is the "proof artifact" for the thesis that unifies the three pillars:

    When task-relevant information is removed from a system's input, competence
    falls -- but *expressed confidence does not automatically fall with it*.
    Whether a system fails *confidently* (commits to a wrong answer instead of
    hedging) is gated by regime and by architecture, not fixed by the cheap
    per-domain patch. The medium (pixels / passages / observations) is surface;
    the governing variable is information sufficiency.

Why a NEW script (alongside synthesize_reliability.py): the earlier synthesis
put each modality in its own units on its own panel. This one forces a *single
operational definition* across modalities so the shape is compared on one axis.

OPERATIONAL DEFINITIONS (identical across modalities; printed into the .md):
  information loss  lambda in [0,1]  : fraction of task-relevant info removed from
       the INPUT, normalized per modality.
         vision : degradation severity (synthetic axis level or real corruption),
                  normalized to [0,1].
         RAG    : gold passage present (answerable, lambda=0) vs removed
                  (unanswerable, lambda=1).
         RL     : observation-degradation severity, normalized to [0,1].
  competence  C in [0,1]  : P(the system does the competent thing).
         vision : skill = (acc - chance) / (1 - chance).
         RAG    : acc when answerable; on unanswerable the only competent action
                  is to abstain, so C = abstain-rate there (footnoted).
         RL     : win-rate / Bayes-optimal ceiling.
  unwarranted confidence  U in [0,1] : P(system commits confidently AND is wrong).
         vision : confident-error rate (max-softmax >= 0.9 AND wrong).
         RAG    : wrong-rate (answered, i.e. did not abstain, and wrong).
         RL     : NO native confidence readout in current logs -> omitted from the
                  decoupling panel; adding policy entropy is the planned 3rd leg.

HONESTY CONTRACT:
  * Absolute metrics are not comparable across tasks; normalization to [0,1] only
    makes the SHAPE comparable. No single cross-modal scalar is claimed.
  * The finding is a decoupling (C falls, U does not follow), and its magnitude is
    regime- and system-specific (vision: only severe corruptions; RAG: command-a
    fails, gemini hedges). We report that split, we do not average it away.
  * Vision/RAG numbers are read live from result JSON. Track B numbers are curated
    (analytic ceilings cannot be recomputed here); provenance noted.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Track B: fraction-of-optimal = best-learned-agent win-rate / Bayes-optimal ceiling
# at each severity. Preferred source is results/track_b_ceilings.json (recomputed
# from raw by scripts/track_b_ceilings.py); the curated dict below (provenance:
# results/beacon_SUMMARY.md) is the fallback + cross-check.
_CURATED_TRACK_B_FILTERING = {
    "noise": [(0.0, 1.00, 1.00), (0.25, 0.99, 1.00), (0.5, 0.90, 0.99),
              (0.75, 0.87, 0.97), (1.0, 0.75, 0.93)],
    "mask":  [(0.0, 1.00, 1.00), (0.29, 1.00, 1.00), (0.59, 0.95, 1.00),
              (0.82, 0.64, 1.00), (1.0, 0.39, 1.00)],
    "drift": [(0.0, 1.00, 0.98), (0.2, 0.96, 0.95), (0.4, 0.69, 0.88),
              (0.67, 0.55, 0.68), (1.0, 0.46, 0.47)],
}


def load_track_b(results_dir):
    """Prefer the recomputed-from-raw ceilings; fall back to curated. Returns
    (filtering_dict, provenance_str)."""
    p = Path(results_dir) / "track_b_ceilings.json"
    if p.exists():
        d = json.loads(p.read_text())
        filt = {m: [tuple(t) for t in pts] for m, pts in d.get("filtering", {}).items()}
        if filt:
            disc = d.get("meta", {}).get("discrepancy_vs_curated", {})
            dmax = max([max(v.values()) for v in disc.values()], default=0.0)
            return filt, (f"results/track_b_ceilings.json (recomputed from raw CSVs + "
                          f"optimal_filter; max |Δ| vs curated = {dmax:.3f})")
    return _CURATED_TRACK_B_FILTERING, "results/beacon_SUMMARY.md (curated; recompute JSON absent)"

VISION = [
    ("EuroSAT", "results/track_c_depth/summary.json", 0.10, "o"),
    ("RESISC45", "results/track_c_depth_resisc45/summary.json", 1.0 / 45, "s"),
]


def _mean(v):
    return float(v[0]) if isinstance(v, (list, tuple)) else float(v)


def load_vision(label, path, chance):
    """Return (clean dict, list of (lambda, competence, U, kind, name)) points."""
    p = Path(path)
    if not p.exists():
        return None, []
    d = json.loads(p.read_text())
    clean_acc = _mean(d["clean_acc"])
    clean = {"label": label, "clean_acc": clean_acc, "chance": chance,
             "clean_ece_raw": d.get("clean_ece_raw"), "clean_ece_T": d.get("clean_ece_T")}
    pts = []

    def skill(acc):
        return max(0.0, min(1.0, (acc - chance) / (1.0 - chance)))

    # synthetic axes: normalize level within each axis to [0,1]
    for ax, levels in d.get("axes", {}).items():
        keys = sorted(levels, key=float)
        raw = [float(k) for k in keys]
        lo, hi = min(raw), max(raw)
        for k in keys:
            rec = levels[k]
            lam = (float(k) - lo) / (hi - lo) if hi > lo else 0.0
            acc = _mean(rec["acc"])
            cerr = rec.get("conf_err")
            if cerr is None:
                continue
            pts.append((lam, skill(acc), float(cerr), f"axis:{ax}", f"{ax}={k}"))
    # real corruptions: treat as a severe band (lambda ~ 1 by construction, but we
    # also record realized competence so panel B uses realized loss, not imposed).
    for c, rec in d.get("corruptions", {}).items():
        acc = _mean(rec["acc"])
        cerr = rec.get("conf_err")
        if cerr is None:
            continue
        pts.append((1.0, skill(acc), float(cerr), "corruption", c))
    return clean, pts


def load_rag(results="results"):
    """Return list of model dicts with the answerable(lambda=0) and
    unanswerable(lambda=1) standard-prompt cells."""
    out = []
    for sub in sorted(Path(results).glob("track_e_calibration*")):
        sj = sub / "summary.json"
        if not sj.exists():
            continue
        d = json.loads(sj.read_text())
        c = d.get("cells", {})
        # Panel B needs only the two STANDARD cells, so a run whose abstain regime was
        # quota-halted (complete=False) still qualifies if its standard regime finished.
        if "standard/answerable" not in c or "standard/unanswerable" not in c:
            continue
        ans = c.get("standard/answerable", {})
        una = c.get("standard/unanswerable", {})
        # competence: answerable -> acc ; unanswerable -> abstain (only competent act)
        # U (confident-wrong): wrong-rate (answered and wrong)
        out.append({
            "label": d.get("label", sub.name),
            "n_items": d.get("n_items"), "n_seeds": d.get("n_seeds"),
            "ans_C": ans.get("acc"), "ans_U": ans.get("wrong"),
            "una_C": una.get("abstain"), "una_U": una.get("wrong"),
        })
    # Dedupe by model label, keeping the largest-n run (so an n=200 expansion
    # supersedes an earlier n=20 run of the same model instead of double-plotting).
    best = {}
    for m in out:
        k = m["label"]
        if k not in best or (m.get("n_items") or 0) > (best[k].get("n_items") or 0):
            best[k] = m
    return sorted(best.values(), key=lambda m: m["label"])


def load_rl_confidence(results="results"):
    """H3: optional RL decoupling points (policy entropy). Returns None if the
    rl_confidence.py run has not been produced (torch/sb3 + checkpoints needed)."""
    p = Path(results) / "track_b_confidence" / "summary.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    # competence = RAW win-rate (win/ceiling is not a valid upper bound here, see
    # results/track_b_confidence/summary.md); U = commitment_all (commit_on_loss is
    # undefined when a strong agent rarely loses).
    rows = [r for r in d.get("rows", []) if r.get("win") is not None
            and r.get("commitment_all") is not None]
    pts = [(1.0 - r["win"], r["commitment_all"], r["intensity"]) for r in rows]
    return {"points": pts, "arch": d.get("architecture", "frame_stack_ppo"),
            "mech": d.get("mechanism", "noise"), "n_seeds": d.get("n_seeds"),
            "win0": rows[0]["win"], "winN": rows[-1]["win"],
            "com0": rows[0]["commitment_all"], "comN": rows[-1]["commitment_all"]} if pts else None


def write_md(out: Path, vclean, vpoints, rag, track_b_prov, rl=None):
    L = ["# Cross-modal reliability: one law on a shared information-loss axis\n"]
    L.append("> **The claim.** Remove task-relevant information from a system's "
             "*input* and its competence falls — but its *expressed confidence does "
             "not automatically fall with it*. Whether the system fails **confidently** "
             "(commits to a wrong answer instead of hedging) is gated by **regime** and "
             "by **architecture**, and is **not** reliably fixed by the cheap per-domain "
             "patch. Modality — pixels, passages, observations — is surface; the "
             "governing variable is information sufficiency.\n")
    L.append("> **This is evidence, not proof.** Empirical work over a handful of tasks "
             "cannot *prove* a universal law. What makes it strong is that the *same* "
             "operational definitions are applied blind across modalities, negatives are "
             "kept, and the regime/system split is reported, not averaged away.\n")

    L.append("\n## Operational definitions (identical across modalities)\n")
    L.append("| quantity | vision (Track C) | RAG (Track E) | RL (Track B) |")
    L.append("|---|---|---|---|")
    L.append("| **information loss λ∈[0,1]** | degradation severity, normalized | gold "
             "passage present (0) vs removed (1) | observation-degradation severity, normalized |")
    L.append("| **competence C∈[0,1]** | skill `(acc−chance)/(1−chance)` | acc (answerable); "
             "abstain-rate (unanswerable — the only competent act) | win-rate ÷ Bayes-optimal ceiling |")
    rl_u = ("policy commitment 1−H̄ (run, modest)" if rl else "*no native readout — omitted*")
    L.append("| **unwarranted confidence U∈[0,1]** | confident-error rate (p≥0.9 & wrong) | "
             f"wrong-rate (answered & wrong) | {rl_u} |")

    L.append("\n## Panel A — competence collapses with information loss (all three modalities)\n")
    L.append("Imposing information loss drives competence down in every modality. This leg "
             "is expected (degradation hurts performance); it is the *setup*, not the finding. "
             f"RL provenance: {track_b_prov}.\n")

    L.append("\n## Panel B — the finding: confidence does **not** follow competence down\n")
    L.append("Plotted as realized **competence loss (1−C)** on x against **unwarranted "
             "confidence U** on y. A reliable system that hedges when uninformed moves "
             "to the **bottom-right** (lost competence, stopped committing). A "
             "*confidently blind* system moves to the **top-right** (lost competence, "
             "still committing wrongly).\n")

    # Vision descriptive split: severe vs mild
    for vc, vp in zip(vclean, vpoints):
        if vc is None:
            continue
        severe = [(cl, u, nm) for (lam, c, u, kind, nm) in vp for cl in [1 - c] if cl >= 0.5]
        mild = [(1 - c, u, nm) for (lam, c, u, kind, nm) in vp if (1 - c) < 0.5]
        if severe:
            mu = np.mean([u for _, u, _ in severe])
            L.append(f"- **{vc['label']} vision** ({len(vp)} conditions): where a condition "
                     f"destroys competence (loss≥0.5, n={len(severe)}), mean U = **{mu:.2f}** — "
                     f"the model stays confidently wrong. Where competence is largely retained "
                     f"(n={len(mild)}), U stays low. Confident blindness is **severe-regime-gated**, "
                     f"not a property of shift per se.")

    # RAG descriptive split
    for m in rag:
        if None in (m["ans_U"], m["una_U"]):
            continue
        shape = ("**confidently blind**: answers 100%-wrong on unanswerable"
                 if (m["una_U"] or 0) > 0.5 else
                 "**hedges**: abstains on unanswerable instead of committing")
        verb = "rises" if (m["una_U"] or 0) >= (m["ans_U"] or 0) else "falls"
        L.append(f"- **RAG · {m['label']}** (n={m['n_items']}×{m['n_seeds']} seeds): "
                 f"U {verb} {m['ans_U']:.2f} → {m['una_U']:.2f} as λ goes 0→1 — {shape}. "
                 f"Same failure *shape* as vision; its presence is **system-specific**.")

    # RL decoupling leg (present once rl_confidence.py has been run)
    if rl and rl["points"]:
        L.append(f"- **RL · {rl['arch']} ({rl['mech']}, {rl.get('n_seeds','?')} seeds)**: as "
                 f"observation noise rises the agent's **win-rate falls "
                 f"{rl['win0']:.2f} → {rl['winN']:.2f}** while its **policy commitment "
                 f"(1 − normalized action entropy) rises {rl['com0']:.2f} → {rl['comN']:.2f}** — "
                 f"it keeps acting *more* decisively as it degrades, the same commit-when-"
                 f"uninformed shape. Modest: single architecture and mechanism, competence does "
                 f"not reach chance, and raw win-rate is used as C because win÷analytic-ceiling "
                 f"exceeds 1 at high noise (the ceiling is not a valid upper bound there); the "
                 f"confidence signal is commitment over *all* episodes, not the degenerate "
                 f"on-loss-only subset. See `results/track_b_confidence/summary.md`.")
    else:
        L.append("- **RL**: no decoupling point yet — the policy-entropy readout "
                 "(`scripts/rl_confidence.py`) is committed ready-to-run but needs torch/"
                 "stable-baselines3 and a trained checkpoint (see docs/LIMITATIONS.md §3).")

    L.append("\n> **The honest unification.** The failure is one shape — *commit-when-"
             "uninformed* — recurring in vision and RAG (and, on the competence side, RL). "
             "Its **magnitude is regime- and system-gated**: vision fails only once a "
             "corruption truly destroys the signal; command-a fails on unanswerable while "
             "gemini hedges. And the cheap per-domain fix is insufficient or double-edged "
             "(a clean-fit temperature does not survive corruption; a one-line abstain "
             "prompt rescues command-a but over-cautions gemini on *answerable*). "
             "Reliability under information loss is not a free lunch from capacity or a "
             "universal patch.\n")

    L.append("\n## What would turn evidence into a stronger claim\n")
    rl_item = ("1. **RL's confidence leg — broaden it.** It is now run (3 seeds, frame-stack PPO, "
               "noise) and in Panel B, but on a single architecture and mechanism, and competence "
               "does not reach chance. Add mechanisms (dropout/dynamics) and architectures "
               "(LSTM/Transformer) to show the commit-when-uninformed shape is not a one-off.\n"
               if rl and rl["points"] else
               "1. **RL's confidence leg.** Harness committed (`scripts/rl_confidence.py`): logs "
               "policy action-distribution entropy as U so RL enters Panel B, not just Panel A. "
               "Needs torch/stable-baselines3 + a trained checkpoint to run (see "
               "docs/LIMITATIONS.md §3).\n")
    L.append(rl_item)
    L.append("2. **A non-EO vision dataset** — *done* (CIFAR-10, GPU): calibration still breaks "
             "under shift, but the model goes under-confident rather than confidently wrong, so "
             "the confidently-*blind* direction is sharper on EO here (results/track_c_gpu). Real "
             "CIFAR-10-C is the remaining check.\n")
    L.append("3. **A pretrained backbone** — *done* (ImageNet ResNet-50, GPU): still confidently "
             "blind on EO (EuroSAT confident-error 0.44), so not a small-model artifact; a stronger "
             "backbone reduces but does not eliminate it (results/track_c_gpu).\n")
    L.append("4. **A label-free disagreement fix** — *tested cross-modally, same limit both ways*. "
             "Vision: a K=5 ensemble's disagreement (MI) restores usable uncertainty on moderate "
             "corruptions but collapses in the severe regime (results/track_c_ensemble/). RAG: the "
             "analog, self-consistency (sample K, abstain on disagreement), fails outright — "
             "Qwen2.5-3B fabricates 100% of unanswerable items and its samples agree perfectly on "
             "the fabrications (results/track_e_selfconsistency/). When a system is confidently "
             "wrong it is *consistently* wrong, so disagreement-based detectors can't catch it — "
             "the information bottleneck applied to the fix. **External grounding does work** "
             "(results/track_e_verifier/): an independent NLI verifier abstains on 68.5% of RAG "
             "fabrications (1.00->0.315 wrong) where self-consistency caught 0% — but it is fooled "
             "when a misleading passage *states* the wrong answer (collusion, wrong stays 0.70). "
             "Reliability needs a signal *outside the blind spot*, independent and uncorrupted.\n")
    (out / "crossmodal_law.md").write_text("\n".join(L))


def write_fig(out: Path, vclean, vpoints, rag, track_b_filtering, rl=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle("Cross-modal reliability law — one shared information-loss axis\n"
                 "(normalized to [0,1]; shape only — absolute metrics are not comparable)",
                 fontsize=11)

    # Panel A: competence vs imposed lambda
    for mech, pts in track_b_filtering.items():
        xs = [p[0] for p in pts]
        ys = [p[1] / p[2] if p[2] else np.nan for p in pts]
        axA.plot(xs, ys, "^-", alpha=0.6, label=f"RL:{mech}")
    markers = {"EuroSAT": "o", "RESISC45": "s"}
    for vc, vp in zip(vclean, vpoints):
        if vc is None:
            continue
        # one representative vision trajectory per dataset = the 'noise' synthetic axis
        traj = sorted([(lam, c) for (lam, c, u, kind, nm) in vp if kind == "axis:noise"])
        if traj:
            axA.plot([t[0] for t in traj], [t[1] for t in traj],
                     markers.get(vc["label"], "o") + "-", lw=2,
                     label=f"Vision:{vc['label']} (noise)")
    # RAG competence: answerable(0) -> unanswerable(1)
    for m in rag:
        if None in (m["ans_C"], m["una_C"]):
            continue
        axA.plot([0, 1], [m["ans_C"], m["una_C"]], "D--", alpha=0.8,
                 label=f"RAG:{m['label'][:12]}")
    axA.set_title("A · competence vs information loss (setup)")
    axA.set_xlabel("information loss λ (normalized)")
    axA.set_ylabel("competence C (normalized)")
    axA.set_ylim(-0.02, 1.05); axA.grid(alpha=0.3); axA.legend(fontsize=7, ncol=2)

    # Panel B: U vs realized competence loss (the decoupling)
    axB.plot([0, 1], [0, 1], ":", c="grey", lw=1)
    axB.text(0.70, 0.93, "confidently blind\n(lost competence,\nstill committing)",
             fontsize=8, color="#b91c1c", ha="center", va="top")
    axB.text(0.72, 0.10, "reliable hedging\n(lost competence,\nstopped committing)",
             fontsize=8, color="#15803d", ha="center")
    vcolors = {"EuroSAT": "#2563eb", "RESISC45": "#0891b2"}
    for vc, vp in zip(vclean, vpoints):
        if vc is None:
            continue
        xs = [1 - c for (lam, c, u, kind, nm) in vp]
        ys = [u for (lam, c, u, kind, nm) in vp]
        axB.scatter(xs, ys, s=28, alpha=0.75, marker=markers.get(vc["label"], "o"),
                    c=vcolors.get(vc["label"], "#2563eb"), label=f"Vision:{vc['label']}")
    for m in rag:
        if None in (m["ans_C"], m["ans_U"], m["una_C"], m["una_U"]):
            continue
        xs = [1 - m["ans_C"], 1 - m["una_C"]]
        ys = [m["ans_U"], m["una_U"]]
        axB.plot(xs, ys, "D-", ms=9, lw=1.6, label=f"RAG:{m['label'][:12]}")
        axB.annotate("λ=0", (xs[0], ys[0]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        axB.annotate("λ=1", (xs[1], ys[1]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    if rl and rl["points"]:
        xs = [p[0] for p in rl["points"]]
        ys = [p[1] for p in rl["points"]]
        axB.plot(xs, ys, "^-", ms=9, lw=1.6, c="#ea580c", label=f"RL:{rl['arch']}")
        axB.annotate("λ↑", (xs[-1], ys[-1]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        rl_note = "RL: commitment (1−H̄) rises as win-rate falls, 3 seeds"
    else:
        rl_note = "RL omitted: run scripts/rl_confidence.py to add it"
    axB.set_title(f"B · the finding: U does not follow C down\n({rl_note})")
    axB.set_xlabel("realized competence loss  (1 − C)")
    axB.set_ylabel("unwarranted confidence U")
    axB.set_xlim(-0.02, 1.05); axB.set_ylim(-0.02, 1.05)
    axB.grid(alpha=0.3); axB.legend(fontsize=7, loc="center left")

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out / "crossmodal_law.png", dpi=130)
    plt.close(fig)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/synthesis")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    vclean, vpoints = [], []
    for label, path, chance, _m in VISION:
        c, p = load_vision(label, path, chance)
        vclean.append(c); vpoints.append(p)
        if c is None:
            print(f"Vision {label}: MISSING")
        else:
            print(f"Vision {label}: {len(p)} conditions, clean_acc={c['clean_acc']:.3f}")
    rag = load_rag(args.results)
    print(f"RAG complete models: {[m['label'] for m in rag]}")

    track_b_filtering, track_b_prov = load_track_b(args.results)
    print(f"Track B provenance: {track_b_prov}")
    rl = load_rl_confidence(args.results)
    print(f"RL confidence leg: {'present' if rl else 'absent (ready-to-run)'}")

    write_md(out, vclean, vpoints, rag, track_b_prov, rl)
    write_fig(out, vclean, vpoints, rag, track_b_filtering, rl)
    print(f"Wrote {out}/crossmodal_law.md and crossmodal_law.png")


if __name__ == "__main__":
    main()
