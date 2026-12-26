"""One figure from summary.json: python memory_threshold/figure.py DIR"""
import json, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = sys.argv[1]; J = json.load(open(f"{d}/summary.json")); L = J["life"]; PS = [.03, .1, .2, .35, .5]
INK, GREY, GRID = "#191919", "#666666", "#e7e7e7"; BLUE, ORANGE = "#257de0", "#f47230"; RAMP = {1: "#9ec5f4", 3: "#5a9fee", 5: "#257de0", 9: "#0d3f7a"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10, "axes.titlelocation": "left"})
fig, ax = plt.subplots(2, 2, figsize=(10, 7.6)); ax = ax.ravel()
for a, how, nm in ((ax[0], "crude", "A. One model repair, crude damage"), (ax[1], "realistic", "B. One model repair, realistic damage")):
    for R in (1, 3, 5, 9):
        y = [L[f"main|one|{R}|{how}|{p}"] for p in PS]
        a.plot(PS, [v[0] for v in y], color=RAMP[R], lw=2, marker="o", ms=6, label=f"{R} cop{'y' if R == 1 else 'ies'}"); a.fill_between(PS, [v[1] for v in y], [v[2] for v in y], color=RAMP[R], alpha=.08, lw=0)
    a.plot(PS, [L[f"main|vote|9|{how}|{p}"][0] for p in PS], color=GREY, lw=1.5, ls="--", label="9 copies, vote in code")
    a.set(title=nm, xlabel="chance that a copy is damaged, per step", ylabel="survival (average over 20 steps)", ylim=(0, 1.3), yticks=[0, .2, .4, .6, .8, 1]); a.legend(frameon=False, labelcolor=GREY, ncols=3, loc="upper right", fontsize=8, columnspacing=1.2)
a = ax[2]; P = [x for x in J["predictions"] if x["cell"][0] == "main"]
a.plot([0, 1], [0, 1], color=GREY, lw=1)
for arm, mk, nm in (("one", "o", "one repair for all copies"), (None, "s", "a repair per copy")):
    q = [x for x in P if (x["cell"][1] == "one") == (arm == "one")]
    a.scatter([x["joint"] for x in q], [x["seen"] for x in q], s=46, marker=mk, color=BLUE, edgecolor="white", lw=1, label=nm, zorder=3)
q = [x for x in P if x["cell"][1] != "one"]
a.scatter([x["independent"] for x in q], [x["seen"] for x in q], s=46, marker="^", color=ORANGE, edgecolor="white", lw=1, label="a repair per copy, shared mistakes ignored", zorder=2)
a.set(title="C. Predicted from single repairs against observed", xlabel="predicted survival", ylabel="observed survival", xlim=(0, 1.03), ylim=(0, 1.3), yticks=[0, .2, .4, .6, .8, 1]); a.legend(frameon=False, labelcolor=GREY, loc="upper left")
a = ax[3]; arms = [("none", "no repair"), ("one", "one repair for all"), ("indep", "a repair per copy"), ("varied", "+ varied order, wording"), ("mixed", "+ second model"), ("vote", "vote in code")][::-1]
for how, c, o in (("crude", BLUE, .13), ("realistic", ORANGE, -.13)):
    y = [L[f"main|{k}|5|{how}|0.2"] for k, _ in arms]; pos = [i + o for i in range(len(arms))]
    a.hlines(pos, [v[1] for v in y], [v[2] for v in y], color=c, lw=2); a.scatter([v[0] for v in y], pos, s=46, color=c, edgecolor="white", lw=1, zorder=3, label=f"{how} damage")
a.set_yticks(range(len(arms)), [n for _, n in arms]); a.set(title="D. Ways to repair: 5 copies, 20% damage per step", xlabel="survival (average over 20 steps)", xlim=(0, 1.03), ylim=(-.6, len(arms) + .3)); a.legend(frameon=False, labelcolor=GREY, loc="upper right", ncols=2)
for a in ax: a.grid(color=GRID, lw=.7); a.set_axisbelow(True); a.tick_params(length=0)
fig.tight_layout(); fig.savefig(f"{d}/figure.png", dpi=200)
