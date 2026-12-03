"""Fig. 4: per-case relative difference of PCE against each baseline on the 288 blind cases, by size."""
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from common import COL2, DERIVED, NAME, OI, read_csv, setup
from scifig_style import save_exact

setup(COL2, 60)
rows = read_csv(DERIVED / "paired-differences.csv")
data = defaultdict(list)
for r in rows:
    data[r["method"], r["size"]].append(100 * float(r["relative"]))
near = ["eoh", "evodr", "Urgent-ATC", "Graph-Residual"]
far = ["Periodic-ATC", "RH-ALNS", "RH-MILP"]
sizes = [("S", OI["sky"]), ("M", OI["blue"]), ("L", OI["purple"])]
assert all(len(data[m, s]) == 96 for m in near + far for s, _ in sizes), "96 blind cases per size"

fig, axes = plt.subplots(1, 2, layout="constrained", gridspec_kw=dict(width_ratios=[4, 3]))
for ax, group in zip(axes, (near, far)):
    for i, m in enumerate(group):
        for j, (s, color) in enumerate(sizes):
            pos = i + (j - 1) * 0.26
            ax.boxplot([data[m, s]], positions=[pos], widths=0.2, whis=(10, 90), showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=color, edgecolor="black", lw=0.5, alpha=0.85),
                       medianprops=dict(color="black", lw=0.8), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
    ax.axhline(0, color="black", lw=0.6, ls="--", zorder=0)
    ax.set_xticks(range(len(group)), [NAME[m] for m in group])
    ax.set_xlim(-0.6, len(group) - 0.4)
    ax.set_ylabel("Difference of PCE (%)")
for ax, group in zip(axes, (near, far)):
    lo = min(np.percentile(data[m, s], 10) for m in group for s, _ in sizes)
    hi = max(np.percentile(data[m, s], 90) for m in group for s, _ in sizes)
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, max(hi, 0) + pad)
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="black", lw=0.5) for _, c in sizes]
fig.legend(handles, [f"Size {s}" for s, _ in sizes], loc="outside upper center", ncol=3, handlelength=1.2, columnspacing=1.6)
for ax, tag in zip(axes, "ab"):
    ax.set_title(f"({tag})", loc="left", fontsize=8, pad=2)
save_exact(fig, "fig-paired")
