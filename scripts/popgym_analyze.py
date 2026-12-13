#!/usr/bin/env python3
"""Analyse the POPGym external-validity sweep: build a 2-panel figure
(retention + filtering) and a findings note. Reads results/popgym/results.csv.

Self-contained; safe to re-run as more data lands (it just uses whatever rows
are present). Usage: .venv/bin/python scripts/popgym_analyze.py
"""
import csv, os, math, collections

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(HERE, "results", "popgym", "results.csv")
FIGDIR = os.path.join(HERE, "results", "figures")
NOTE = os.path.join(HERE, "results", "popgym_findings.md")
os.makedirs(FIGDIR, exist_ok=True)

AGENTS = ["mlp", "stack4", "xf", "lstm"]
AGENT_LABEL = {"mlp": "MLP (no memory)", "stack4": "frame-stack (win 4)",
               "xf": "Transformer (win 16)", "lstm": "LSTM"}
# ordered env groups for the two panels
RETENTION = [("popgym-RepeatPreviousEasy-v0", "k=4"),
             ("popgym-RepeatPreviousMedium-v0", "k=32"),
             ("popgym-RepeatPreviousHard-v0", "k=64")]
FILTERING = [("popgym-PositionOnlyCartPoleEasy-v0", "CartPole\n(clean)"),
             ("popgym-NoisyPositionOnlyCartPoleEasy-v0", "CartPole\n(noisy)")]


def load():
    rows = collections.defaultdict(list)   # (env,agent) -> [mean_return,...]
    with open(CSV) as f:
        for r in csv.DictReader(f):
            rows[(r["env"], r["agent"])].append(float(r["mean_return"]))
    stats = {}
    for k, v in rows.items():
        m = sum(v) / len(v)
        sd = (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5 if len(v) > 1 else 0.0
        stats[k] = (m, sd, len(v))
    return stats


def fmt(stats, env):
    out = []
    for a in AGENTS:
        if (env, a) in stats:
            m, sd, n = stats[(env, a)]
            out.append(f"{a}={m:.2f}±{sd:.2f}(n{n})")
    return "  ".join(out)


def make_figure(stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    colors = {"mlp": "#9e9e9e", "stack4": "#1f77b4", "xf": "#d62728", "lstm": "#2ca02c"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, groups, title in [
        (axes[0], RETENTION, "Retention  (RepeatPrevious: recall k steps back)"),
        (axes[1], FILTERING, "Filtering  (Position-Only CartPole: infer velocity)")]:
        labels = [g[1] for g in groups]
        x = np.arange(len(groups)); w = 0.2
        for i, a in enumerate(AGENTS):
            ys = [stats.get((g[0], a), (float('nan'),))[0] for g in groups]
            es = [stats.get((g[0], a), (0, 0))[1] for g in groups]
            ax.bar(x + (i - 1.5) * w, ys, w, yerr=es, capsize=2,
                   label=AGENT_LABEL[a], color=colors[a])
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel("mean episodic return (POPGym-normalised)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("POPGym external validity: memory helps retention, a short window suffices for filtering",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(FIGDIR, "popgym_external_validity.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    return out


def make_note(stats):
    lines = []
    lines.append("# POPGym external-validity findings\n")
    lines.append("Independent replication of the beacon study's two-axis result on the public "
                 "POPGym benchmark. Metric: mean episodic return (POPGym-normalised; ~1 solved, "
                 "~0 chance, negative worse-than-chance). 3 seeds/cell unless noted. Fast agents "
                 "(MLP/stack4/xf) 500k steps; LSTM 300k (RecurrentPPO is slow on POPGym — its "
                 "long-horizon numbers are budget-limited, not capability claims).\n")
    lines.append("## Retention — RepeatPrevious (recall the token k steps back)\n")
    for env, lab in RETENTION:
        lines.append(f"- **{lab}**: {fmt(stats, env)}")
    lines.append("\n**Reading:** recall capacity tracks window length. At k=4 every agent with a "
                 "window >=4 solves it (stack4, xf, lstm) and the memoryless MLP fails. At k=32 and "
                 "k=64 *every* bounded-window agent fails, and the LSTM does not learn the latch "
                 "within budget — matching the beacon-blackout crossover.\n")
    lines.append("## Filtering — Position-Only CartPole (velocity hidden, must be inferred)\n")
    for env, lab in FILTERING:
        lines.append(f"- **{lab.replace(chr(10),' ')}**: {fmt(stats, env)}")
    lines.append("\n**Reading:** filtering needs *some* memory but only a short one. Clean: MLP "
                 "fails (can't infer velocity from one frame) while any windowed/recurrent agent "
                 "solves it perfectly. Noisy: a short window (stack4) does best; crucially the "
                 "longer-window Transformer does *worse* — extra memory dilutes rather than denoises "
                 "an i.i.d.-noisy observation. So 'more memory' is not uniformly better; it depends "
                 "on whether the task is retention- or filtering-bound.\n")
    lines.append("## Why this matters\n")
    lines.append("The same filtering-vs-retention dissociation found in our controlled beacon "
                 "environment reproduces on an independent, widely-used benchmark with a different "
                 "task family — evidence the distinction is a property of the problem structure, not "
                 "an artefact of our environment.\n")
    with open(NOTE, "w") as f:
        f.write("\n".join(lines) + "\n")
    return NOTE


if __name__ == "__main__":
    stats = load()
    note = make_note(stats)
    print("wrote", note)
    try:
        fig = make_figure(stats)
        print("wrote", fig)
    except Exception as e:
        print("figure skipped:", e)
