"""Fig. 7: evolved parameters of the ten design runs between their bounds, with the starting values.

Reads paper_assets/derived/designs.csv (results/formal-designs.csv); bounds and starting values are those of
pce2/search.py (FIELDS) and pce2/policy.py (DEFAULT), repeated in derive.py. An arrow leads from the starting value
of a parameter to the median of the ten evolved values.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import ACCENT, ACCENT_DARK, COL1, DERIVED, INK, read_csv, save, setup

PARAMS = (("window", (3, 9), 5, "{:.0f}"), ("forecast", (1, 4), 2, "{:.0f}"), ("width", (6, 14), 10, "{:.0f}"),
          ("capacity", (0.05, 3.0), 0.4, "{:g}"), ("flow", (0.01, 0.5), 0.12, "{:g}"),
          ("buffer", (0.0, 0.35), 0.1, "{:g}"), ("travel", (0.0, 0.4), 0.08, "{:g}"),
          ("urgency", (0.8, 4.0), 2.0, "{:g}"), ("surge", (0.1, 1.5), 0.6, "{:g}"))
LABEL = {"window": "Window $w$", "forecast": "Forecast $F$", "width": "Width $B$",
         "capacity": "Clearance $\\lambda_{\\mathrm{c}}$", "flow": "Flow $\\lambda_{\\mathrm{f}}$",
         "buffer": "Buffer $\\beta$", "travel": "Travel $\\lambda_\\tau$",
         "urgency": "Look-ahead $\\xi$", "surge": "Gain $g$"}
designs = read_csv(DERIVED / "designs.csv")
setup(COL1, 62)
fig, ax = plt.subplots()
rng = np.random.default_rng(7)
for i, (p, (lo, hi), start, fmt) in enumerate(PARAMS):
    vals = np.array([float(d[p]) for d in designs])
    pos = (vals - lo) / (hi - lo)
    s0 = (start - lo) / (hi - lo)
    ax.plot([0, 1], [i, i], color="#CFCFCF", lw=2.2, solid_capstyle="butt", zorder=1)
    med = float(np.median(pos))
    if abs(med - s0) > 0.04:
        ax.annotate("", xy=(med, i + 0.33), xytext=(s0, i + 0.33), zorder=2,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", color=ACCENT, lw=0.7,
                                    shrinkA=0, shrinkB=0))
    jitter = rng.uniform(-0.15, 0.15, size=len(vals))
    dep = np.array([d["deployed"] == "True" for d in designs])
    ax.scatter(pos[~dep], i + jitter[~dep], s=9, facecolors="white", edgecolors=ACCENT, linewidths=0.6, zorder=3)
    ax.scatter(pos[dep], [i] * int(dep.sum()), s=17, color=ACCENT_DARK, edgecolors="white", linewidths=0.5, zorder=4)
    ax.plot([s0, s0], [i - 0.27, i + 0.27], color=INK, lw=1.1, solid_capstyle="butt", zorder=2)
    ax.text(-0.045, i, fmt.format(lo), ha="right", va="center", fontsize=7.5)
    ax.text(1.045, i, fmt.format(hi), ha="left", va="center", fontsize=7.5)
ax.set_yticks(range(len(PARAMS)))
ax.set_yticklabels([LABEL[p] for p, *_ in PARAMS])
ax.set_ylim(len(PARAMS) - 0.45, -0.55)
ax.set_xlim(-0.17, 1.17)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_xlabel("Position between the lower and the upper bound")
ax.grid(False)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[
    Line2D([], [], ls="", marker="|", color=INK, ms=6, mew=1.1, label="starting value"),
    Line2D([], [], ls="", marker="o", mfc="white", mec=ACCENT, mew=0.6, ms=3.2, label="evolved run"),
    Line2D([], [], ls="", marker="o", color=ACCENT_DARK, mec="white", mew=0.5, ms=4.4, label="deployed run"),
    Line2D([], [], color=ACCENT, lw=0.7, marker=">", ms=2.6, markevery=[1], label="median shift")],
    loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=4, handletextpad=0.15, columnspacing=0.7,
    borderaxespad=0, handlelength=1.3)
save(fig, "fig-parameters")
