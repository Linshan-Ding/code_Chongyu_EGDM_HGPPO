"""Fig. 5: reduction in mean tardiness by FARS relative to each compared method at every factor level of the main set.

Reads paper_assets/derived/factors.csv (means over the design runs of each method on the cases of a factor level).
Each row is one level of a factor. A circle gives the reduction relative to one compared method, 100 (1 - FARS /
method), and the filled circle the reduction relative to the compared method with the lowest mean at that level,
which is the margin quoted in the text. The right axis gives the mean of FARS in minutes.
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import ACCENT, ACCENT_DARK, COL1, CONTROLS, DERIVED, FARS, read_csv, save, setup, tint

GROUPS = (("Size", "size", ("S", "M", "L")), ("Scenario", "scenario", ("D1", "D3", "D4")),
          ("Load $\\rho$", "load", ("0.9", "1.2")), ("Relocation $\\eta$", "relocation", ("0.5", "2.0")))
mean = {(r["method"], r["factor"], r["level"]): float(r["mean"]) for r in read_csv(DERIVED / "factors.csv")}
setup(COL1, 58)
fig, ax = plt.subplots()
ticks, labels, right, y = [], [], [], 0.0
for g, (title, factor, levels) in enumerate(GROUPS):
    first = y
    for level in levels:
        base = mean[(FARS, factor, level)]
        gain = sorted(100.0 * (1.0 - base / mean[(m, factor, level)]) for m in CONTROLS)
        assert gain[0] > 0, (factor, level)             # FARS has the lowest mean at every level
        ax.plot([gain[0], gain[-1]], [y, y], color=tint(ACCENT, 0.72), lw=1.6, solid_capstyle="round", zorder=2)
        ax.scatter(gain[1:], [y] * 5, s=11, facecolors="white", edgecolors=ACCENT, linewidths=0.6, zorder=3)
        ax.scatter(gain[:1], [y], s=14, color=ACCENT_DARK, edgecolors="white", linewidths=0.4, zorder=4)
        ticks.append(y)
        labels.append(level)
        right.append(f"{base:.1f}")
        y += 1.0
    ax.text(-0.215, (first + y - 1.0) / 2, title, transform=ax.get_yaxis_transform(), ha="right", va="center")
    if g < len(GROUPS) - 1:
        ax.axhline(y - 0.25, color="#D9D9D9", lw=0.4, zorder=1)
    y += 0.5
ax.set_xlim(0.0, 17.0)
ax.set_ylim(y - 0.9, -0.6)
ax.set_yticks(ticks)
ax.set_yticklabels(labels)
ax.tick_params(axis="y", length=0)
ax.grid(axis="y", visible=False)
ax.set_xticks([0, 5, 10, 15])
ax.set_xlabel("Reduction in mean tardiness by FARS (%)")
twin = ax.twinx()
twin.set_ylim(ax.get_ylim())
twin.set_yticks(ticks)
twin.set_yticklabels(right)
twin.tick_params(axis="y", length=0)
twin.grid(False)
twin.set_ylabel("Mean tardiness of FARS (min)", rotation=270, labelpad=9.5)
for side in twin.spines.values():
    side.set_visible(False)
ax.legend(handles=[
    Line2D([], [], ls="", marker="o", mfc="white", mec=ACCENT, mew=0.6, ms=3.3, label="against each compared method"),
    Line2D([], [], ls="", marker="o", color=ACCENT_DARK, mec="white", mew=0.4, ms=4.0,
           label="against the best of them")],
    loc="lower center", bbox_to_anchor=(0.42, 1.005), ncol=2, handletextpad=0.15, columnspacing=0.9,
    borderaxespad=0, handlelength=1.2)
save(fig, "fig-factors")
