"""Main figure, from the scored summaries. python paper/figure.py"""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
L = lambda f: json.load(open(f"results/second_look/{f}.json")); NAME = {"Qwen3-VL-2B-Instruct": "Qwen3-VL 2B", "InternVL3-2B-hf": "InternVL3 2B", "gemma-4-26b-a4b-it": "Gemma 4 26B"}
W, C, R, S = L("summary_when"), L("summary_confirm"), L("summary_remember"), L("summary")
get = {"Satellite pictures": lambda m: {q: W[m]["by_first_view"][q]["blind_minus_plain"] for q in ("poor", "good")} if m in W else {"poor": S[m]["diff_after_look_5"]["blind - plain"]},
       "Indoor photos, planned confirmation": lambda m: C[m]["weighed_minus_read_by_first_view"], "Indoor photos, second fresh set": lambda m: R[m]["weighed_minus_plain"]}
INK, MUTED, GRID, BG = "#191919", "#666666", "#e7e7e7", "#ffffff"; COL = {"poor": "#257de0", "good": "#f47230"}; MK = {"poor": "o", "good": "s"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.3), sharex=True, sharey=True, facecolor=BG)
for a, (t, g) in zip(ax, get.items()):
    a.set_facecolor(BG); a.set_title(t, fontsize=10, loc="left"); a.axvline(0, color=MUTED, lw=1); a.grid(axis="x", color=GRID, lw=.8); a.set_axisbelow(True)
    for i, m in enumerate(NAME):
        for q, d in (("poor", .16), ("good", -.16)):
            v = g(m).get(q)
            if v is None: continue
            x, lo, hi = (100 * z for z in v); a.plot([lo, hi], [2 - i + d] * 2, color=COL[q], lw=2, solid_capstyle="round"); a.plot(x, 2 - i + d, MK[q], color=COL[q], ms=8, mec=BG, mew=1.2, label=f"{q.capitalize()} first view" if i == 0 else None)
            if q == "poor": a.annotate(f"{int(x + .5):+d}", (hi, 2 - i + d), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    a.set_yticks([2, 1, 0], NAME.values()); a.set_ylim(-.5, 2.5); a.set_xlim(-20, 40); a.tick_params(length=0); [a.spines[k].set_visible(False) for k in a.spines]
fig.supxlabel("Accuracy gained by not reading the note, in points (bars: 95% intervals)", fontsize=9.5, color=MUTED)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(1, 1.0)); fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig("paper/figure1.png", dpi=200, facecolor=BG)
