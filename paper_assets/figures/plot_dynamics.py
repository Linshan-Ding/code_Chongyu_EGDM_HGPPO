"""Fig. 8: search progress of the 17 program-evolution methods of the pre-registered study, with FARS and PCE-R.

Reads paper_assets/derived/dynamics.csv and dynamics-ends.csv (derive.py, from results/study.json.gz). A line gives,
for one method, the mean over its design runs of the test-panel mean tardiness of the program that a run would
return after a given number of simulated orders. A run keeps its final program after it stops. FARS and PCE-R were
evaluated on this panel after the study, so only their final designs are shown, at their simulation cost.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import ACCENT, COL1, CONTEXT, CONTEXT_LIGHT, DERIVED, FARS, read_csv, save, setup

curve = read_csv(DERIVED / "dynamics.csv")
ends = read_csv(DERIVED / "dynamics-ends.csv")
setup(COL1, 54)
fig, ax = plt.subplots()
methods = sorted({r["method"] for r in curve})
for compared in (False, True):                      # the compared methods of Section V-B are drawn last, on top
    for m in methods:
        rows = [r for r in curve if r["method"] == m]
        if (rows[0]["compared"] == "True") != compared:
            continue
        x = np.array([float(r["orders"]) for r in rows])
        y = np.array([float(r["test_mean"]) for r in rows])
        ax.step(x, y, where="post", color=CONTEXT if compared else CONTEXT_LIGHT, lw=0.9 if compared else 0.7,
                zorder=3 if compared else 2)
        ax.scatter([x[-1]], [y[-1]], s=5, color=CONTEXT if compared else CONTEXT_LIGHT, zorder=3 if compared else 2,
                   linewidths=0)
WHITE = dict(facecolor="white", edgecolor="none", pad=0.8)
for m, color, marker, size, label, dx, ha in ((FARS, ACCENT, "D", 24, "FARS", 0.58, "right"),
                                              ("pce-revised", CONTEXT, "s", 17, "PCE-R", 1.22, "left")):
    x = np.array([float(r["orders"]) for r in ends if r["method"] == m])
    y = np.array([float(r["test_mean"]) for r in ends if r["method"] == m])
    ax.plot([x.mean(), x.mean()], [y.min(), y.max()], color=color, lw=1.1, solid_capstyle="butt", zorder=4)
    ax.scatter([x.mean()], [y.mean()], s=size, marker=marker, color=color, edgecolors="white", linewidths=0.6, zorder=5)
    ax.text(x.mean() * dx, y.mean() + 0.15 if m == FARS else 10.84, label, ha=ha, va="center", fontsize=8, bbox=WHITE,
            zorder=6)
last = [r for r in curve if r["method"] == "gphh-10x"][-1]
ax.text(float(last["orders"]) * 0.86, float(last["test_mean"]) - 0.08, "GPHH-10\u00d7", ha="right", va="top",
        fontsize=8, bbox=WHITE, zorder=6)
first = [r for r in curve if r["method"] == "eoh"][0]
ax.text(2.9e3, float(first["test_mean"]) + 0.07, "starting program", ha="left", va="bottom", fontsize=8,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=4)
ax.set_xscale("log")
ax.set_xlim(2.5e3, 6e6)
ax.set_ylim(9.55, 12.8)
ax.set_xlabel("Simulated orders of a design run")
ax.set_ylabel("Mean tardiness on the test panel (min)")
ax.minorticks_off()
ax.legend(handles=[
    Line2D([], [], color=CONTEXT, lw=0.9, label="5 compared methods"),
    Line2D([], [], color=CONTEXT_LIGHT, lw=0.7, label="12 other methods")],
    loc="lower left", handlelength=1.5, handletextpad=0.5, labelspacing=0.25, borderaxespad=0.5, frameon=True,
    facecolor="white", edgecolor="none", framealpha=1)
save(fig, "fig-dynamics")
