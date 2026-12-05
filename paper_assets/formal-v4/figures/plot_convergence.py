"""Fig. 3: incumbent tardiness on the 36 diagnostic cases after every round, against rounds and charged episodes."""
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from common import COL2, DERIVED, FORMAL, NAME, PCE, STYLE, read_csv, setup
from scifig_style import save_exact

setup(COL2, 58)
rows = read_csv(FORMAL / "search-curves.csv")
per_seed = defaultdict(dict)
for r in rows:
    per_seed[r["method"], int(r["seed"])][int(r["generation"])] = (float(r["diagnostic_tardiness"]), int(r["charged_episodes"]))
summary = {(r["method"], int(r["generation"])): r for r in read_csv(DERIVED / "search-curve-summary.csv")}
order = [PCE, "always", "adaptive", "random-workflow", "eoh", "evodr"]
seeds = sorted({s for _, s in per_seed})
rounds = sorted({g for (_, g) in summary})

fig, axes = plt.subplots(1, 2, layout="constrained")
for m in order:
    color, ls, mk = STYLE[m]
    z = np.array([[per_seed[m, s][g][0] for g in rounds] for s in seeds])
    e = np.array([[per_seed[m, s][g][1] for g in rounds] for s in seeds])
    mean_z = z.mean(axis=0)
    assert np.allclose(mean_z, [float(summary[m, g]["mean_diagnostic"]) for g in rounds]), "curve differs from derived summary"
    kw = dict(color=color, ls=ls, lw=1.1 if m == PCE else 0.8, label=NAME[m], zorder=3 if m == PCE else 2)
    axes[0].plot(rounds, mean_z, **kw)
    axes[1].plot(e.mean(axis=0), mean_z, **kw)
    if m == PCE:
        axes[0].fill_between(rounds, z.min(axis=0), z.max(axis=0), color=color, alpha=0.15, lw=0, zorder=1)
axes[0].set_xlabel("Round")
axes[1].set_xlabel("Charged simulation episodes per run")
for ax in axes:
    ax.set_ylabel("Diagnostic tardiness (min)")
    ax.set_ylim(207.5, 218.5)
axes[0].set_xlim(0, rounds[-1])
axes[1].set_xlim(0, 2100)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside upper center", ncol=6, handlelength=2.4, columnspacing=1.4)
for ax, tag in zip(axes, "ab"):
    ax.set_title(f"({tag})", loc="left", fontsize=8, pad=2)
save_exact(fig, "fig-convergence")
