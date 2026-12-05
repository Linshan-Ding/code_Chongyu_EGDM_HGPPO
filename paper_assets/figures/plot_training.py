"""Fig. 4: search curves. The archive-best program after every round (lowest mean on the 144 selection cases among
all programs archived so far) scored on the selection panel (top) and on the 36 diagnostic cases (bottom)."""
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from common import ARMS, COL2, COLOR, DERIVED, LINE, LLM, NAME, PCE, SEED_LINE, SEED_NAME, SEEDS, read_csv, setup, tint
from scifig_style import save_exact

setup(COL2, 92)
curve = defaultdict(dict)
for r in read_csv(DERIVED / "curves.csv"):
    if r["study"] == "pce-ablation-v1" or r["method"] in (LLM, "eoh", "evodr"):
        curve[r["method"], int(r["seed"])][int(r["generation"])] = (float(r["selection"]), float(r["diagnostic"]))
rounds = np.arange(31)
assert all(sorted(v) == list(rounds) for v in curve.values()), "every run has rounds 0 to 30"


def series(m, s, i):
    return np.array([curve[m, s][g][i] for g in rounds])


fig, axes = plt.subplots(2, 4, layout="constrained", sharex=True, sharey="row")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.04)
for row, (i, label, lim) in enumerate(((0, "Selection-panel tardiness (min)", (232.6, 240.6)),
                                         (1, "Diagnostic-panel tardiness (min)", (208.0, 219.0)))):
    for col, m in enumerate(ARMS):
        ax = axes[row, col]
        for s in SEEDS:
            ax.plot(rounds, series(m, s, i), drawstyle="steps-post", color=tint(COLOR[m], 0.45), ls=SEED_LINE[s], lw=0.8)
        ax.plot(rounds, np.mean([series(m, s, i) for s in SEEDS], axis=0), drawstyle="steps-post", color=COLOR[m],
                lw=1.6)
        ax.set_title(f"({'abcdefgh'[4 * row + col]}) {NAME[m]}", loc="left", fontsize=8, pad=2)
    ax = axes[row, 3]
    for m in (*ARMS, LLM, "eoh", "evodr"):
        ax.plot(rounds, np.mean([series(m, s, i) for s in SEEDS], axis=0), drawstyle="steps-post", color=COLOR[m],
                ls=LINE[m], lw=1.4 if m == PCE else 1.0, zorder=3 if m == PCE else 2)
    ax.set_title(f"({'abcdefgh'[4 * row + 3]}) Three-run means", loc="left", fontsize=8, pad=2)
    axes[row, 0].set_ylabel(label)
    axes[row, 0].set_ylim(*lim)
for ax in axes[1]:
    ax.set_xlabel("Round")
for ax in axes.flat:
    ax.set_xlim(0, 30)
    ax.set_xticks([0, 10, 20, 30])
# Legends: line styles of the runs (panels a-c, e-g) inside panel (a), colors of the methods (panels d, h) above.
from matplotlib.lines import Line2D  # noqa: E402

runs = [Line2D([], [], color="0.55", ls=SEED_LINE[s], lw=0.8, label=f"Run {SEED_NAME[s]}") for s in SEEDS]
runs.append(Line2D([], [], color="0.15", lw=1.6, label="Three-run mean"))
methods = [Line2D([], [], color=COLOR[m], ls=LINE[m], lw=1.4 if m == PCE else 1.0, label=NAME[m])
           for m in (*ARMS, LLM, "eoh", "evodr")]
axes[0, 0].legend(handles=runs, loc="upper right", handlelength=2.2, fontsize=7, borderaxespad=0.3, labelspacing=0.2,
                  frameon=True, framealpha=1.0, edgecolor="none", fancybox=False)
fig.legend(handles=methods, loc="outside upper center", ncol=6, handlelength=2.6, columnspacing=1.6)
save_exact(fig, "fig-training")
