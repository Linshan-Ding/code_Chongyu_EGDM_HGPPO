"""Fig. 3: ratio of the case values of FARS and of the strongest compared method of each test set.

Reads results/formal-cases.csv (design-averaged case values) and paper_assets/derived/summary.json (strongest
control per set, by mean) and paper_assets/derived/contrasts.csv (wins and losses).
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from common import COL2, DERIVED, FARS, NAME, RESULTS, SET_NAME, SETS, SIZE_COLOR, SIZE_MARK, read_csv, setup
from scifig_style import save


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
setup(COL2, 56)
fig, axes = plt.subplots(1, 3, sharey=True)
for k, (ax, e) in enumerate(zip(axes, SETS)):
    ctl = best[e]
    rows = [r for r in cases if member(r, e)]
    for size in "SML":
        xs = np.array([float(r[ctl]) for r in rows if r["size"] == size])
        ys = np.array([float(r[FARS]) for r in rows if r["size"] == size]) / xs
        ax.scatter(xs, ys, s=7, marker=SIZE_MARK[size], facecolors="none", edgecolors=SIZE_COLOR[size],
                   linewidths=0.6, label=f"size {size}")
    ax.axhline(1.0, color="black", lw=0.6, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 300)
    ax.set_ylim(0.1, 5)
    ax.set_yticks([0.125, 0.25, 0.5, 1, 2, 4])
    ax.set_yticklabels(["1/8", "1/4", "1/2", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlabel(f"Case mean tardiness of {NAME[ctl]} (min)")
    c = con[(e, ctl)]
    ax.text(0.03, 0.97, f"({'abc'[k]}) {SET_NAME[e]}: FARS lower\nin {c['better']} of {len(rows)} cases",
            transform=ax.transAxes, ha="left", va="top", fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
axes[0].set_ylabel("Ratio FARS / compared method")
axes[2].legend(loc="lower right", handletextpad=0.2, borderaxespad=0.3, labelspacing=0.25, frameon=True,
               facecolor="white", edgecolor="none", framealpha=1)
fig.subplots_adjust(wspace=0.06)
save(fig, "fig-cases")
