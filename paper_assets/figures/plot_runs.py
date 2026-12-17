"""Fig. 3: mean tardiness of every design run of the seven methods on the main and the generalization set.

Reads paper_assets/derived/runs.csv (derive.py, from results/study.json.gz). Each open circle is one design run,
the diamond is the mean of the runs of a method and the bar is its 95% confidence interval (Student's t). The D4 set
has the same panel in the supplement (plot_dfour.py).
"""
import matplotlib.pyplot as plt

from common import COL2, DERIVED, NAME, REPORTED, SET_NAME, method_order, panel_label, read_csv, save, setup
from panels import draw_runs

runs = read_csv(DERIVED / "runs.csv")
order = method_order()
setup(COL2, 43)
fig, axes = plt.subplots(1, len(REPORTED), sharey=True)
for k, (ax, e) in enumerate(zip(axes, REPORTED)):
    draw_runs(ax, e, runs, order)
    ax.set_xlabel("Mean tardiness of a design run (min)")
    panel_label(ax, f"({'ab'[k]}) {SET_NAME[e]}", loc="upper right")
axes[0].set_yticklabels([NAME[m] for m in order])
fig.subplots_adjust(wspace=0.04)
save(fig, "fig-runs")
