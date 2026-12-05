"""Fig. 5: per-case relative difference of the deployed PCE program from each baseline on the test panel, by size."""
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from common import COL2, DERIVED, NAME, SIZE_COLOR, read_csv, setup
from scifig_style import save_exact

setup(COL2, 56)
rel = defaultdict(list)
for r in read_csv(DERIVED / "paired-differences.csv"):
    rel[r["method"], r["size"]].append(100 * float(r["relative"]))
groups = (("eoh", "evodr", "Urgent-ATC", "Graph-Residual"), ("Periodic-ATC", "RH-ALNS", "RH-MILP"))
assert all(len(rel[m, s]) == 96 for g in groups for m in g for s in "SML")

fig, axes = plt.subplots(1, 2, layout="constrained", gridspec_kw={"width_ratios": [4, 3]})
fig.get_layout_engine().set(w_pad=0.02, wspace=0.04)
for ax, methods, lim, tag in zip(axes, groups, ((-32, 16), (-60, 6)), "ab"):
    for i, m in enumerate(methods):
        for j, s in enumerate("SML"):
            v = np.array(rel[m, s])
            x = i + (j - 1) * 0.26
            q10, q25, q50, q75, q90 = np.percentile(v, [10, 25, 50, 75, 90])
            ax.add_patch(plt.Rectangle((x - 0.1, q25), 0.2, q75 - q25, facecolor=SIZE_COLOR[s], edgecolor="black",
                                       lw=0.5, zorder=3))
            ax.plot([x, x], [q10, q25], color="black", lw=0.5, zorder=2)
            ax.plot([x, x], [q75, q90], color="black", lw=0.5, zorder=2)
            ax.plot([x - 0.06, x + 0.06], [q10, q10], color="black", lw=0.5, zorder=2)
            ax.plot([x - 0.06, x + 0.06], [q90, q90], color="black", lw=0.5, zorder=2)
            ax.plot([x - 0.1, x + 0.1], [q50, q50], color="white", lw=1.0, zorder=4)
            ax.plot(x, v.mean(), marker="D", ms=2.4, mfc="white", mec="black", mew=0.4, zorder=5)
    ax.axhline(0, color="black", lw=0.6, zorder=1)
    ax.set_xticks(range(len(methods)), [NAME[m] for m in methods])
    ax.set_xlim(-0.55, len(methods) - 0.45)
    ax.set_ylim(*lim)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"({tag})", loc="left", fontsize=8, pad=2)
axes[0].set_ylabel("Relative difference (%)")
handles = [Patch(facecolor=SIZE_COLOR[s], edgecolor="black", lw=0.5, label=f"Size {s}") for s in "SML"]
handles.append(plt.Line2D([], [], ls="none", marker="D", ms=2.4, mfc="white", mec="black", mew=0.4, label="Mean"))
fig.legend(handles=handles, loc="outside upper center", ncol=4, handlelength=1.4, columnspacing=1.6)
save_exact(fig, "fig-paired")
