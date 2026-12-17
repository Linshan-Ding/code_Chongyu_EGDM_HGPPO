"""Fig. S1 of the supplement: the results on the D4 set that the manuscript does not show.

By the author's decision of 2026-12-17 the manuscript reports the main and the generalization set, and the D4 set is
reported in the supplement. The three panels are those of Figs. 3, 4 and 6 of the manuscript for this set, drawn by
the same functions (panels.py): (a) the design runs, (b) the case means of FARS relative to PCE-RC, the compared
method with the lowest mean on the set, and (c) the ablation changes. Reads derived/runs.csv, results/
formal-cases.csv, derived/summary.json, derived/contrasts.csv, derived/ablation.csv and derived/ablation-runs.csv.
"""
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import COL2, DERIVED, INK, NAME, RESULTS, SIZE_MARK, method_order, read_csv, save, setup
from panels import draw_ablation, draw_cases, draw_runs

E = "d4"
ARMS = (("A1", "No forecast\norders (A1)"), ("A2", "No pressure\nresponse (A2)"), ("A3", "No clearance\nterm (A3)"),
        ("A4", "No rollouts\n(A4)"))
runs = read_csv(DERIVED / "runs.csv")
cases = read_csv(RESULTS / "formal-cases.csv")
best = json.loads((DERIVED / "summary.json").read_text(encoding="utf-8"))["best_control"][E]
con = {(r["set"], r["control"]): r for r in read_csv(DERIVED / "contrasts.csv")}
ab = {(r["panel"], r["arm"]): r for r in read_csv(DERIVED / "ablation.csv")}
per_run = read_csv(DERIVED / "ablation-runs.csv")
order = method_order()                     # sorted by the main-set mean, as in Fig. 3 of the manuscript



def title(ax, text):
    """Panel title above the frame: inside it, a tag would cover a run of FARS in (a) and the interval of A1 in (c)."""
    ax.set_title(text, loc="left", fontsize=8, pad=3.0)


setup(COL2, 55)
fig = plt.figure()
# columns: runs | room for the ratio axis | cases | strip | room for the ablation names | ablations
grid = fig.add_gridspec(1, 6, width_ratios=[1.0, 0.27, 1.0, 0.15, 0.47, 0.78], wspace=0.0)
ax_runs = fig.add_subplot(grid[0, 0])
ax_cases = fig.add_subplot(grid[0, 2])
ax_side = fig.add_subplot(grid[0, 3], sharey=ax_cases)
ax_ab = fig.add_subplot(grid[0, 5])

draw_runs(ax_runs, E, runs, order)
ax_runs.set_yticklabels([NAME[m] for m in order])
ax_runs.set_xlabel("Mean tardiness of a design run (min)")
title(ax_runs, "(a) Design runs")

lower, total = draw_cases(ax_cases, ax_side, E, cases, best, con[(E, best)])
ax_cases.set_xlabel(f"Case mean of {NAME[best]} (min)")
ax_cases.set_ylabel(f"Ratio FARS / {NAME[best]}")
title(ax_cases, f"(b) Case means, FARS lower in {lower} of {total}")
ax_cases.legend(handles=[Line2D([], [], ls="", marker=SIZE_MARK[s], mfc="none", mec=INK, mew=0.6, ms=3.4,
                                label=f"size {s}") for s in "SML"],
                loc="lower right", handletextpad=0.1, borderaxespad=0.3, labelspacing=0.25, frameon=True,
                facecolor="white", edgecolor="none", framealpha=1)

draw_ablation(ax_ab, (E,), ARMS, ab, per_run)
ax_ab.set_xlabel("Change in mean tardiness (min)")
title(ax_ab, "(c) Ablations")
save(fig, "fig-dfour")
