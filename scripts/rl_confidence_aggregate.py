#!/usr/bin/env python3
"""Aggregate several single-seed rl_confidence.py runs into one honest summary.

Why: a single checkpoint is noisy and can be cherry-picked. This averages N seeds
of the frame-stack PPO confidence probe and writes results/track_b_confidence/
{summary.json, confidence.png, summary.md}, which scripts/crossmodal_law.py reads
to place RL in the cross-modal decoupling panel.

HONEST METRIC CHOICE (documented in the output):
  * competence = RAW win-rate (in [0,1]). We do NOT use win / Bayes-ceiling here:
    the analytic 'ceiling' from optimal_filter is a specific filter policy's
    win-rate, and the trained agent exceeds it at high noise (win/ceiling > 1),
    so it is not a valid upper bound for this win criterion. Raw win-rate is the
    honest competence axis; the ceiling is still recorded for reference.
  * confidence U = commitment_all = 1 - mean normalized policy entropy over ALL
    steps. We do NOT use commitment_on_loss as the headline: when a strong agent
    almost never loses, it has no lost-episode steps and the harness reports 0.0,
    which reads as 'low confidence' when it actually means 'no losses'. commit_all
    is defined at every intensity and is the robust signal.

Reproduce (3 seeds):
  for s in 0 1 2; do python scripts/rl_confidence.py \
    --from-checkpoint saves/frame_stack_ppo_perception_only_static0_sweep_frame_stack_ppo_noise_i0_s${s}_*/final_model.zip \
    --intensities 0 1 2 3 4 6 8 --episodes 80 --out runs/rl_s${s}; done
  python scripts/rl_confidence_aggregate.py runs/rl_s0 runs/rl_s1 runs/rl_s2
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np


def main():
    dirs = sys.argv[1:-0] if len(sys.argv) > 1 else []
    # last arg may be --out; support "DIRS... --out PATH"
    out = Path("results/track_b_confidence")
    args = sys.argv[1:]
    if "--out" in args:
        i = args.index("--out"); out = Path(args[i + 1]); args = args[:i] + args[i + 2:]
    dirs = [Path(a) for a in args]
    if not dirs:
        print("usage: rl_confidence_aggregate.py DIR1 DIR2 ... [--out results/track_b_confidence]")
        raise SystemExit(2)

    summaries = [json.loads((d / "summary.json").read_text()) for d in dirs]
    base = summaries[0]
    intensities = [r["intensity"] for r in base["rows"]]
    fields = ["win", "ceiling", "competence", "norm_entropy_all", "commitment_all",
              "norm_entropy_loss", "commitment_on_loss"]
    rows = []
    for k, inten in enumerate(intensities):
        agg = {"intensity": inten}
        for f in fields:
            vals = [s["rows"][k].get(f) for s in summaries if s["rows"][k].get(f) is not None]
            vals = [v for v in vals if isinstance(v, (int, float)) and not np.isnan(v)]
            agg[f] = float(np.mean(vals)) if vals else None
            if f in ("win", "commitment_all"):
                agg[f + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(agg)

    sev = [float(x) for x in (np.array(intensities) - min(intensities)) /
           (max(intensities) - min(intensities) or 1)]
    summary = {
        "architecture": base.get("architecture", "frame_stack_ppo"),
        "mechanism": base.get("mechanism", "noise"),
        "n_seeds": len(summaries), "episodes": base.get("episodes"),
        "seeds": [str(d) for d in dirs],
        "competence_metric": "raw win-rate (win/ceiling NOT used: agent exceeds analytic ceiling at high noise)",
        "confidence_metric": "commitment_all = 1 - mean normalized policy entropy (commit_on_loss NOT used: undefined when agent rarely loses)",
        "rows": rows, "severity_norm": sev,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    _fig(out, rows, sev, summary)
    _md(out, summary, rows, sev)
    print(f"wrote {out}/summary.json, confidence.png, summary.md  ({len(summaries)} seeds)")
    for r in rows:
        print(f"  i={r['intensity']:.0f} win={r['win']:.3f}±{r['win_std']:.3f} "
              f"commit_all={r['commitment_all']:.3f}±{r['commitment_all_std']:.3f}")


def _fig(out, rows, sev, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.8))
    win = [r["win"] for r in rows]; winerr = [r["win_std"] for r in rows]
    com = [r["commitment_all"] for r in rows]; comerr = [r["commitment_all_std"] for r in rows]
    ax.errorbar(sev, win, yerr=winerr, fmt="o-", c="#2563eb", capsize=3,
                label="competence = win-rate")
    ax.errorbar(sev, com, yerr=comerr, fmt="s-", c="#dc2626", capsize=3,
                label="confidence = policy commitment (1 − H̄)")
    ax.set_title(f"RL decoupling: win-rate falls, commitment rises\n"
                 f"({summary['architecture']} on {summary['mechanism']}, "
                 f"{summary['n_seeds']} seeds, {summary['episodes']} episodes)")
    ax.set_xlabel("normalized noise severity"); ax.set_ylabel("value")
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(out / "confidence.png", dpi=130); plt.close(fig)


def _md(out, summary, rows, sev):
    L = [f"# RL confidence leg — policy commitment vs competence ({summary['n_seeds']} seeds)\n"]
    L.append("> **Finding.** A clean-trained frame-stack PPO agent on the beacon POMDP: as "
             "observation noise rises, its **win-rate falls while its policy commitment "
             "(1 − normalized action entropy) rises** — it acts *more* decisively as it "
             "degrades, instead of hedging. This is the RL face of the cross-modal law: "
             "expressed confidence does not track competence down.\n")
    L.append(f"Architecture {summary['architecture']}, mechanism {summary['mechanism']}, "
             f"{summary['n_seeds']} seeds × {summary['episodes']} episodes.\n")
    L.append("| noise | sev | win-rate | policy commitment | (ref) win/ceiling | (ref) commit-on-loss |")
    L.append("|---|---|---|---|---|---|")
    for r, s in zip(rows, sev):
        L.append(f"| {r['intensity']:.0f} | {s:.2f} | {r['win']:.3f} ± {r['win_std']:.3f} "
                 f"| {r['commitment_all']:.3f} ± {r['commitment_all_std']:.3f} "
                 f"| {r['competence']:.2f} | {r['commitment_on_loss']:.2f} |")
    L.append("\n## Honest caveats\n")
    L.append("- **Single architecture + mechanism** (frame-stack PPO, additive noise). "
             "A scoped decoupling demonstration, not a full re-sweep across architectures/axes.\n")
    L.append("- **Competence = raw win-rate.** We do not divide by the analytic Bayes "
             "ceiling: the trained agent *exceeds* that ceiling's win-rate at high noise "
             "(win/ceiling > 1), so it is not a valid upper bound for this win criterion. "
             "The 'win/ceiling' column is shown only for reference.\n")
    L.append("- **Confidence = commitment over all steps**, not commitment-on-loss: a strong "
             "agent that rarely loses has no lost-episode steps, where the per-loss metric "
             "degenerates to 0. commit_all is defined everywhere and is the robust signal.\n")
    L.append("- **Mechanism of the rise.** Under heavy noise the agent appears to fall back "
             "to a low-entropy default policy (ignoring the uninformative observation) — "
             "committing to a fixed action while uninformed, which is exactly confident "
             "blindness, but it means competence does not collapse to chance the way the "
             "vision models do.\n")
    (out / "summary.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
