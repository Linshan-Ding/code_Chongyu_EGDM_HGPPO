"""Fig. 6: change in mean tardiness when one part of FARS is disabled, for every design run and on average.

Reads paper_assets/derived/ablation.csv (means and two-level bootstrap 95% intervals of the released ablation
results, results/ablation/) and derived/ablation-runs.csv (the change of each of the ten design runs).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import ACCENT, COL1, DERIVED, INK, SETS, SET_MARK, SET_NAME, read_csv, save, setup, tint

ARMS = (("A1", "No forecast\norders (A1)"), ("A2", "No pressure\nresponse (A2)"), ("A3", "No clearance\nterm (A3)"),
        ("A4", "No rollouts\n(A4)"))
ab = {(r["panel"], r["arm"]): r for r in read_csv(DERIVED / "ablation.csv")}
per_run = read_csv(DERIVED / "ablation-runs.csv")
setup(COL1, 60)
fig, ax = plt.subplots()
offset = {"main": -0.26, "d4": 0.0, "generalisation": 0.26}
rng = np.random.default_rng(3)
for i, (arm, _) in enumerate(ARMS):
    if i % 2 == 0:
        ax.axhspan(i - 0.5, i + 0.5, color="#F4F4F4", zorder=0, linewidth=0)
    for e in SETS:
        r = ab[(e, arm)]
        y = i + offset[e]
        v = np.array([float(x["change"]) for x in per_run if (x["panel"], x["arm"]) == (e, arm)])
        ax.scatter(v, y + rng.uniform(-0.055, 0.055, len(v)), s=6, marker=SET_MARK[e], facecolors="white",
                   edgecolors=tint(ACCENT, 0.4), linewidths=0.5, zorder=2)
        x, low, high = float(r["change"]), float(r["low"]), float(r["high"])
        ax.plot([low, high], [y, y], color=ACCENT, lw=1.3, solid_capstyle="butt", zorder=3)
        ax.scatter([x], [y], s=19, marker=SET_MARK[e], color=ACCENT, edgecolors="white", linewidths=0.6, zorder=4)
ax.axvline(0, color=INK, lw=0.6, zorder=1)
ax.set_yticks(range(len(ARMS)))
ax.set_yticklabels([label for _, label in ARMS])
ax.set_ylim(len(ARMS) - 0.5, -0.5)
ax.set_xlabel("Change in mean tardiness against FARS (min)")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[Line2D([], [], color=ACCENT, lw=1.3, marker=SET_MARK[e], ms=3.8, mec="white", mew=0.5,
                          label=SET_NAME[e]) for e in SETS],
          loc="upper right", handlelength=1.5, handletextpad=0.4, borderaxespad=0.4, labelspacing=0.3, frameon=True,
          facecolor="white", edgecolor="none", framealpha=1)
save(fig, "fig-ablation")
