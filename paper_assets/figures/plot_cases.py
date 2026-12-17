"""Fig. 4: ratio of the case means of FARS and of the best compared method of each test set.

Reads results/formal-cases.csv (case means averaged over the design runs of each method), paper_assets/derived/
summary.json (best compared method per set, by mean) and derived/contrasts.csv (wins and losses). Blue marks a case
on which FARS had the lower mean and gray a case on which it had the higher one. The strip at the right of each
panel counts the cases by their ratio.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import (ACCENT, COL2, CONTEXT, DERIVED, FARS, INK, NAME, RESULTS, SETS, SET_NAME, SIZE_MARK,
                    panel_label, read_csv, save, setup)


def member(row, endpoint):
    part, scenario = row["part"], row["scenario"]
    if endpoint == "main":
        return part == "main"
    if endpoint == "d4":
        return part in ("main", "stress") and scenario == "D4"
    return part in ("tight", "unseen")


cases = read_csv(RESULTS / "formal-cases.csv")
best = json.loads((DERIVED / "summary.json").read_text(encoding="utf-8"))["best_control"]
con = {(r["set"], r["control"]): r for r in read_csv(DERIVED / "contrasts.csv")}
setup(COL2, 51)
fig = plt.figure()
grid = fig.add_gridspec(1, 8, width_ratios=[1, 0.17, 0.045, 1, 0.17, 0.045, 1, 0.17], wspace=0.0)
EDGES = 2.0 ** np.arange(-3.25, 2.26, 0.25)          # bins of a quarter octave with an edge at a ratio of 1
main_axes = []
for k, e in enumerate(SETS):
    ax = fig.add_subplot(grid[0, 3 * k], sharey=main_axes[0] if main_axes else None)
    side = fig.add_subplot(grid[0, 3 * k + 1], sharey=ax)
    main_axes.append(ax)
    ctl = best[e]
    rows = [r for r in cases if member(r, e)]
    x_all = np.array([float(r[ctl]) for r in rows])
    ratio = np.array([float(r[FARS]) for r in rows]) / x_all
    for size in "SML":
        pick = np.array([r["size"] == size for r in rows])
        for lower, color in ((True, ACCENT), (False, CONTEXT)):
            sel = pick & ((ratio < 1) == lower)
            ax.scatter(x_all[sel], ratio[sel], s=8, marker=SIZE_MARK[size], facecolors="none", edgecolors=color,
                       linewidths=0.6, zorder=3)
    for a in (ax, side):
        a.axhline(1.0, color=INK, lw=0.6, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 300)
    ax.set_ylim(0.1, 5.6)
    ax.set_yticks([0.125, 0.25, 0.5, 1, 2, 4])
    ax.set_yticklabels(["1/8", "1/4", "1/2", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlabel(f"Case mean of {NAME[ctl]} (min)")
    c = con[(e, ctl)]
    assert int(c["better"]) == int((ratio < 1).sum()) and int(c["worse"]) == int((ratio > 1).sum())
    panel_label(ax, f"({'abc'[k]}) {SET_NAME[e]}\nFARS lower in {c['better']} of {len(rows)} cases", linespacing=1.15)
    counts, _ = np.histogram(np.clip(ratio, EDGES[0] * 1.001, EDGES[-1] * 0.999), bins=EDGES)
    centers = np.sqrt(EDGES[:-1] * EDGES[1:])
    for lo, hi, mid, n in zip(EDGES[:-1], EDGES[1:], centers, counts):
        if n:
            color = ACCENT if mid < 1 else CONTEXT
            side.fill_betweenx([lo * 1.035, hi / 1.035], 0, n, color=color, linewidth=0, zorder=3)
    side.set_xlim(0, counts.max() * 1.12)
    side.set_xticks([int(counts.max() // 10 * 10)] if counts.max() >= 10 else [int(counts.max())])
    side.tick_params(axis="y", which="both", left=False, labelleft=False)
    side.grid(axis="x", visible=False)
    side.set_xlabel("Cases", labelpad=2.0)
    side.xaxis.set_label_coords(0.5, -0.118)
    side.minorticks_off()
    if k:
        ax.tick_params(axis="y", labelleft=False)
main_axes[0].set_ylabel("Ratio FARS / compared method")
main_axes[2].legend(handles=[Line2D([], [], ls="", marker=SIZE_MARK[s], mfc="none", mec=INK, mew=0.6, ms=3.4,
                                    label=f"size {s}") for s in "SML"],
                    loc="lower right", handletextpad=0.1, borderaxespad=0.3, labelspacing=0.25, frameon=True,
                    facecolor="white", edgecolor="none", framealpha=1)
save(fig, "fig-cases")
