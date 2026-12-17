"""Fig. 9: design cost of every run and decision time per episode of the seven methods.

Reads paper_assets/derived/runs.csv (LLM queries, output tokens and simulated orders of every design run) and
derived/decision.csv (decision time per episode by size). The caps are those of configs/study.yaml: 80 queries and
400,000 simulated orders per design run (GPHH-10x was allowed ten times as many orders).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import (COL2, CONTEXT, DERIVED, INK, MUTED, NAME, SIZE_MARK, method_color, method_order, panel_label,
                    read_csv, save, setup, tint)

CAP = {"calls": 80, "orders": 400_000}
runs = read_csv(DERIVED / "runs.csv")
decision = {(r["method"], r["size"]): float(r["seconds"]) for r in read_csv(DERIVED / "decision.csv")}
order = method_order()
setup(COL2, 47)
fig, axes = plt.subplots(1, 4, sharey=True, gridspec_kw={"width_ratios": [0.8, 1, 1, 1]})
rng = np.random.default_rng(5)
WHITE = dict(facecolor="white", edgecolor="none", pad=1.0)
PANELS = (("calls", "LLM queries per run", "linear", (-7, 104)),
          ("tokens", "LLM output tokens per run", "log", (1.6e4, 4e6)),
          ("orders", "Simulated orders per run", "log", (7e4, 2.4e7)))
for k, (ax, (field, label, kind, limits)) in enumerate(zip(axes, PANELS)):
    for row, m in enumerate(order):
        v = np.array([float(r[field]) for r in runs if r["method"] == m])
        color = method_color(m)
        if field != "orders" and v.max() == 0:
            ax.text(0.42, row, "no LLM", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=7.5,
                    color=MUTED, bbox=WHITE, zorder=3)
            continue
        jitter = rng.permutation(np.linspace(-0.2, 0.2, len(v)))
        ax.scatter(v, row + jitter, s=7, facecolors="white", edgecolors=tint(color, 0.25), linewidths=0.55, zorder=2)
        ax.scatter([v.mean()], [row], s=22, marker="D", color=color, edgecolors="white", linewidths=0.6, zorder=4)
    ax.set_xscale(kind)
    ax.set_xlim(*limits)
    if field == "calls":
        ax.set_xticks([0, 20, 40, 60, 80])
    if field in CAP:
        ax.axvline(CAP[field], color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.text(CAP[field] + 3 if kind == "linear" else CAP[field] * 1.22, 0.5, "limit", ha="left", va="center",
                fontsize=7.5, bbox=WHITE, zorder=3)
    ax.set_xlabel(label)
    panel_label(ax, f"({'abc'[k]})", loc="lower right")
ax = axes[3]
for row, m in enumerate(order):
    v = [decision[(m, s)] for s in "SML"]
    color = method_color(m)
    ax.plot(v, [row] * 3, color=tint(color, 0.45), lw=0.8, zorder=2)
    for x, s in zip(v, "SML"):
        ax.scatter([x], [row], s=17, marker=SIZE_MARK[s], color=color, edgecolors="white", linewidths=0.5, zorder=4)
ax.set_xscale("log")
ax.set_xlim(0.13, 90)
ax.set_xticks([1, 10])
ax.set_xticklabels(["1", "10"])
ax.set_xlabel("Decision time per episode (s)")
panel_label(ax, "(d)", loc="lower right")
ax.legend(handles=[Line2D([], [], ls="", marker=SIZE_MARK[s], color=CONTEXT, ms=3.6, label=f"size {s}") for s in "SML"],
          loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=3, handletextpad=0.1, columnspacing=0.8,
          borderaxespad=0, borderpad=0.2)
for ax in axes:
    ax.set_ylim(len(order) - 0.45, -0.55)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.minorticks_off()
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels([NAME[m] for m in order])
fig.subplots_adjust(wspace=0.05)
fig.align_xlabels(axes)
save(fig, "fig-cost")
