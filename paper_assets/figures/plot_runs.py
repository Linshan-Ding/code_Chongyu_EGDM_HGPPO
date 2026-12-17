"""Fig. 3: mean tardiness of every design run of the seven methods on the three test sets.

Reads paper_assets/derived/runs.csv (derive.py, from results/study.json.gz). Each open circle is one design run,
the diamond is the mean of the runs of a method and the bar is its 95% confidence interval (Student's t).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from common import (ACCENT, COL2, DERIVED, FARS, NAME, SETS, SET_NAME, method_color, method_order,
                    panel_label, read_csv, save, setup, tint)

runs = read_csv(DERIVED / "runs.csv")
order = method_order()
setup(COL2, 45)
fig, axes = plt.subplots(1, 3, sharey=True)
rng = np.random.default_rng(11)
for k, (ax, e) in enumerate(zip(axes, SETS)):
    values = {m: np.array([float(r[e]) for r in runs if r["method"] == m]) for m in order}
    ax.axvline(values[FARS].mean(), color=tint(ACCENT, 0.45), lw=0.7, zorder=1)
    for row, m in enumerate(order):
        v = values[m]
        color = method_color(m)
        jitter = rng.permutation(np.linspace(-0.2, 0.2, len(v)))
        ax.scatter(v, row + jitter, s=7, facecolors="white", edgecolors=tint(color, 0.25), linewidths=0.55, zorder=2)
        half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        ax.plot([v.mean() - half, v.mean() + half], [row, row], color=color, lw=1.3, solid_capstyle="butt", zorder=3)
        ax.scatter([v.mean()], [row], s=22, marker="D", color=color, edgecolors="white", linewidths=0.6, zorder=4)
    ax.set_ylim(len(order) - 0.45, -0.55)
    ax.set_yticks(range(len(order)))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.margins(x=0.06)
    ax.set_xlabel("Mean tardiness of a design run (min)")
    panel_label(ax, f"({'abc'[k]}) {SET_NAME[e]}", loc="upper right")
axes[0].set_yticklabels([NAME[m] for m in order])
fig.subplots_adjust(wspace=0.05)
save(fig, "fig-runs")
