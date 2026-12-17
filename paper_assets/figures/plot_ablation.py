"""Fig. 6: change in mean tardiness under each ablation, for every design run and on average.

Reads paper_assets/derived/ablation.csv (means and two-level bootstrap 95% intervals of the released ablation
results, results/ablation/) and derived/ablation-runs.csv (the change of each of the ten design runs). The figure
shows the main and the generalization set.
"""
from io import StringIO

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import ACCENT, COL1, DERIVED, REPORTED, RESULTS, SET_MARK, SET_NAME, read_csv, save, setup
from panels import draw_ablation

ARMS = (("A1", "No forecast\norders (A1)"), ("A2", "No pressure\nresponse (A2)"), ("A3", "No clearance\nterm (A3)"),
        ("A4", "No rollouts\n(A4)"), ("A5", "Random search\n(A5)"))
ab = {(r["panel"], r["arm"]): r for r in read_csv(DERIVED / "ablation.csv")}
per_run = read_csv(DERIVED / "ablation-runs.csv")
setup(COL1, 63)
fig, ax = plt.subplots()
draw_ablation(ax, REPORTED, ARMS, ab, per_run, spacing=0.34)
ax.set_xlabel("Change in mean tardiness against FARS (min)")
ax.legend(handles=[Line2D([], [], color=ACCENT, lw=1.3, marker=SET_MARK[e], ms=3.8, mec="white", mew=0.5,
                          label=SET_NAME[e]) for e in REPORTED],
          loc="upper right", handlelength=1.5, handletextpad=0.4, borderaxespad=0.4, labelspacing=0.3, frameon=True,
          facecolor="white", edgecolor="none", framealpha=1)
save(fig, "fig-ablation")
with plt.rc_context({"svg.hashsalt": "fars", "svg.fonttype": "none"}):
    out = StringIO()
    fig.savefig(out, format="svg", metadata={"Date": None})
    (RESULTS / "ablation" / "effects.svg").write_text(
        "\n".join(line.rstrip() for line in out.getvalue().splitlines()) + "\n",
        encoding="utf-8", newline="\n",
    )
