"""Fig. 5: evolved parameters of the ten design runs within their bounds, with the starting values.

Reads paper_assets/derived/designs.csv (results/formal-designs.csv); bounds and starting values are those of
pce2/search.py (FIELDS) and pce2/policy.py (DEFAULT), repeated in derive.py.
"""
import matplotlib.pyplot as plt
import numpy as np

from common import COL1, DERIVED, OI, read_csv, setup
from scifig_style import save

PARAMS = (("window", (3, 9), 5, "{:.0f}"), ("forecast", (1, 4), 2, "{:.0f}"), ("width", (6, 14), 10, "{:.0f}"),
          ("capacity", (0.05, 3.0), 0.4, "{:g}"), ("flow", (0.01, 0.5), 0.12, "{:g}"),
          ("buffer", (0.0, 0.35), 0.1, "{:g}"), ("travel", (0.0, 0.4), 0.08, "{:g}"),
          ("urgency", (0.8, 4.0), 2.0, "{:g}"), ("surge", (0.1, 1.5), 0.6, "{:g}"))
LABEL = {"window": "window $w$", "forecast": "forecast $F$", "width": "width $B$", "capacity": "clearance $\\lambda_c$",
         "flow": "flow $\\lambda_f$", "buffer": "buffer $\\beta$", "travel": "travel $\\lambda_\\tau$",
         "urgency": "ATC $\\xi$", "surge": "gain $g$"}
designs = read_csv(DERIVED / "designs.csv")
setup(COL1, 70)
fig, ax = plt.subplots()
rng = np.random.default_rng(7)
for i, (p, (lo, hi), start, fmt) in enumerate(PARAMS):
    vals = np.array([float(d[p]) for d in designs])
    pos = (vals - lo) / (hi - lo)
    jitter = rng.uniform(-0.16, 0.16, size=len(vals))
    dep = np.array([d["deployed"] == "True" for d in designs])
    ax.scatter(pos[~dep], i + jitter[~dep], s=9, facecolors="none", edgecolors=OI["blue"], linewidths=0.6,
               label="evolved" if i == 0 else None)
    ax.scatter(pos[dep], i + jitter[dep], s=16, marker="*", color=OI["vermilion"], linewidths=0,
               label="deployed" if i == 0 else None, zorder=3)
    ax.scatter([(start - lo) / (hi - lo)], [i], s=22, marker="|", color="black", linewidths=1.1,
               label="start" if i == 0 else None, zorder=2)
    ax.text(-0.03, i, fmt.format(lo), ha="right", va="center", fontsize=7)
    ax.text(1.03, i, fmt.format(hi), ha="left", va="center", fontsize=7)
ax.set_yticks(range(len(PARAMS)))
ax.set_yticklabels([LABEL[p] for p, *_ in PARAMS])
ax.set_ylim(len(PARAMS) - 0.5, -0.5)
ax.set_xlim(-0.16, 1.16)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("Position between the lower and upper bound")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, handletextpad=0.2, columnspacing=0.9,
          borderaxespad=0)
save(fig, "fig-parameters")
