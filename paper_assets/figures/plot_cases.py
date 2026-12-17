"""Fig. 4: ratio of the case means of FARS and of the best compared method on the main and the generalization set.

Reads results/formal-cases.csv (case means averaged over the design runs of each method), paper_assets/derived/
summary.json (best compared method per set, by mean) and derived/contrasts.csv (wins and losses). Blue marks a case
on which FARS had the lower mean and gray a case on which it had the higher one. The strip at the right of each
panel counts the cases by their ratio. The D4 set has the same panel in the supplement (plot_dfour.py).
"""
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import COL2, DERIVED, INK, NAME, REPORTED, RESULTS, SET_NAME, SIZE_MARK, panel_label, read_csv, save, setup
from panels import draw_cases

cases = read_csv(RESULTS / "formal-cases.csv")
best = json.loads((DERIVED / "summary.json").read_text(encoding="utf-8"))["best_control"]
con = {(r["set"], r["control"]): r for r in read_csv(DERIVED / "contrasts.csv")}
setup(COL2, 51)
fig = plt.figure()
grid = fig.add_gridspec(1, 5, width_ratios=[1, 0.13, 0.03, 1, 0.13], wspace=0.0)
main_axes = []
for k, e in enumerate(REPORTED):
    ax = fig.add_subplot(grid[0, 3 * k], sharey=main_axes[0] if main_axes else None)
    side = fig.add_subplot(grid[0, 3 * k + 1], sharey=ax)
    main_axes.append(ax)
    lower, total = draw_cases(ax, side, e, cases, best[e], con[(e, best[e])])
    ax.set_xlabel(f"Case mean of {NAME[best[e]]} (min)")
    panel_label(ax, f"({'ab'[k]}) {SET_NAME[e]}\nFARS lower in {lower} of {total} cases", linespacing=1.15)
    if k:
        ax.tick_params(axis="y", labelleft=False)
main_axes[0].set_ylabel("Ratio FARS / compared method")
main_axes[-1].legend(handles=[Line2D([], [], ls="", marker=SIZE_MARK[s], mfc="none", mec=INK, mew=0.6, ms=3.4,
                                     label=f"size {s}") for s in "SML"],
                     loc="lower right", handletextpad=0.1, borderaxespad=0.3, labelspacing=0.25, frameon=True,
                     facecolor="white", edgecolor="none", framealpha=1)
save(fig, "fig-cases")
