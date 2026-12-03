"""Fig. 5: conditional children of PCE in confirmation, against the incumbent and against their unconditional twin."""
import matplotlib.pyplot as plt

from common import COL1, OI, PAPER_OUT, read_csv, setup
from scifig_style import save_exact

EPS = 1e-8
setup(COL1, 70)
rows = read_csv(PAPER_OUT / "mechanism-candidates.csv")
x = [float(r["h_minus_incumbent_minutes"]) for r in rows]
y = [float(r["h_minus_u_minutes"]) for r in rows]
both = [r["beats_both"] == "True" for r in rows]
inc = [r["beats_incumbent"] == "True" for r in rows]
groups = [("Beats incumbent and twin", [b for b in both], OI["blue"], "o"),
          ("Beats incumbent only", [i and not b for i, b in zip(inc, both)], OI["vermilion"], "s"),
          ("No gain over incumbent", [not i for i in inc], OI["gray"], "^")]
assert sum(sum(g[1]) for g in groups) == len(rows)

fig, ax = plt.subplots(layout="constrained")
ax.axhline(0, color="black", lw=0.5, ls="--", zorder=0)
ax.axvline(0, color="black", lw=0.5, ls="--", zorder=0)
for label, mask, color, marker in groups:
    xs = [v for v, k in zip(x, mask) if k]
    ys = [v for v, k in zip(y, mask) if k]
    ax.scatter(xs, ys, s=11, marker=marker, facecolor="none" if marker != "o" else color, edgecolor=color, lw=0.7,
               label=f"{label} ({len(xs)})", zorder=3)
ax.set_xlabel("Conditional child minus incumbent (min)")
ax.set_ylabel("Conditional minus unconditional (min)")
ax.set_xlim(-2.9, 1.9)
ax.set_yscale("symlog", linthresh=0.5, linscale=0.6)
ax.set_ylim(-12, 4)
ax.set_yticks([-10, -1, 0, 1], ["$-10$", "$-1$", "0", "1"])
ax.set_yticks([-5, -2, -0.5, 0.5, 2], minor=True)
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="outside upper center", ncol=1, handletextpad=0.3)
save_exact(fig, "fig-mechanism")
