"""Main figure: silent errors by method, and the gain and cost per kind of damage.
Reads results/track_c_damage_aware/<name>.json. Run: python scripts/plot_damage_aware.py [name]"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

name = sys.argv[1] if len(sys.argv) > 1 else "eurosat_scratch"
d = json.load(open(f"results/track_c_damage_aware/{name}.json")); r = d["results"]["noise"]
BLUE, GREY, INK, SOFT, GRID, BG = "#2a78d6", "#b5b3ac", "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
val = lambda n, m: np.mean([z["silent"] for z in r[n][m]])
unseen = lambda m: np.mean([val("gaussian_noise", m), val("impulse_noise", m)])
rows = [("raw", "Plain model"), ("T_clean", "Temperature scaling"), ("ENS", "Ensemble"), ("AUG", "Training on damaged images"),
        ("DAC_degr", "Density-aware calibration*"), ("GATE", "Feature-distance gate"), ("DAH", "Learned correctness head"),
        ("LEE", "Nearest-class distance (2018)*"), ("LINK", "Weakest-link check")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK})
fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 5), width_ratios=[1.15, 1], facecolor=BG)
for i, (m, lab) in enumerate(rows):
    y = len(rows) - i; v = unseen(m) * 100
    a.barh(y, v, height=.56, color=BLUE if m == "LINK" else GREY); a.text(v + 1.2, y, f"{v:.0f}%", va="center", weight="bold" if m == "LINK" else "normal")
a.set_yticks([len(rows) - i for i in range(len(rows))], [q[1] for q in rows]); a.set_xlim(0, 80)
a.set_title("Noisy images accepted and wrong\n(noise was never seen during set-up)", loc="left", fontsize=11.5)
names = {"gaussian_noise": "Gaussian noise", "impulse_noise": "Impulse noise", "spatter": "Spatter", "pixelate": "Pixelation", "motion_blur": "Motion blur", "jpeg_compression": "JPEG", "contrast": "Low contrast"}
order = sorted(names, key=lambda n: val(n, "raw") - val(n, "LINK"))
for y, n in enumerate(order):
    p, q = val(n, "raw") * 100, val(n, "LINK") * 100
    b.plot([p, q], [y, y], color=GRID, lw=3, zorder=1); b.scatter(p, y, s=72, color=GREY, zorder=2, edgecolor=BG, lw=1.5); b.scatter(q, y, s=72, color=BLUE, zorder=3, edgecolor=BG, lw=1.5)
b.scatter([], [], s=72, color=GREY, label="Plain model"); b.scatter([], [], s=72, color=BLUE, label="Weakest-link check"); b.legend(frameon=False, loc="lower right")
b.set_yticks(range(len(order)), [names[n] for n in order]); b.set_xlim(0, 80); b.set_ylim(-.6, len(order) - .4)
b.set_title("Same score by kind of damage: large gains\nwhen severe, a cost when mild", loc="left", fontsize=11.5)
for ax in (a, b):
    ax.set_facecolor(BG); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%"); ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
c = d["config"]
fig.text(.01, .012, f"{dict(eurosat="EuroSAT", resisc45="RESISC45").get(c["dataset"], c["dataset"])}, {dict(scratch="small", resnet50="ResNet-50").get(c["backbone"])} network, mean of {len(c['seeds'])} seeds. Every method accepts about 80% of clean images. * our re-implementation.", fontsize=9, color=SOFT)
fig.tight_layout(rect=(0, .04, 1, 1), w_pad=3); out = f"docs/assets/damage_aware_{name}.png"; fig.savefig(out, dpi=170, facecolor=BG); print(out)
