"""Fig. 4: change in mean tardiness when one mechanism of FARS is switched off, with 95% intervals.

Reads paper_assets/derived/ablation.csv (released ablation results, results/ablation/).
"""
import matplotlib.pyplot as plt

from common import COL1, DERIVED, SET_COLOR, SET_MARK, SET_NAME, SETS, read_csv, setup
from scifig_style import save

ARMS = (("A1", "no forecast\n(A1)"), ("A2", "no pressure\nresponse (A2)"), ("A3", "no clearance\nterm (A3)"),
        ("A4", "no rollouts\n(A4)"))
ab = {(r["panel"], r["arm"]): r for r in read_csv(DERIVED / "ablation.csv")}
setup(COL1, 62)
fig, ax = plt.subplots()
offset = {"main": -0.22, "d4": 0.0, "generalisation": 0.22}
for i, (arm, _) in enumerate(ARMS):
    for e in SETS:
        r = ab[(e, arm)]
        y = i + offset[e]
        x, low, high = float(r["change"]), float(r["low"]), float(r["high"])
        ax.errorbar(x, y, xerr=[[x - low], [high - x]], fmt=SET_MARK[e], color=SET_COLOR[e], ms=3.2, lw=0.8,
                    capsize=1.6, label=SET_NAME[e] if i == 0 else None)
ax.axvline(0, color="black", lw=0.6)
ax.set_yticks(range(len(ARMS)))
ax.set_yticklabels([label for _, label in ARMS])
ax.set_ylim(len(ARMS) - 0.5, -0.5)
ax.set_xlim(-1.0, 7.5)
ax.set_xlabel("Change in mean tardiness against FARS (min)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.3, labelspacing=0.3, frameon=True,
          facecolor="white", edgecolor="none", framealpha=1)
save(fig, "fig-ablation")
