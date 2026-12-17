"""Panels that more than one data figure draws: design runs, case ratios and ablation changes of a test set.

The manuscript shows the main and the generalization set (plot_runs.py, plot_cases.py, plot_ablation.py), and the
supplement shows the same three panels for the D4 set (plot_dfour.py). One drawing function per panel keeps the two
figures identical in every mark, so a reader can compare them directly.
"""
import numpy as np
from scipy import stats

from common import ACCENT, CONTEXT, FARS, INK, SET_MARK, SIZE_MARK, method_color, tint

EDGES = 2.0 ** np.arange(-3.25, 2.26, 0.25)          # bins of a quarter octave with an edge at a ratio of 1
RUN_SEED = {"main": 11, "generalisation": 12, "d4": 13}   # jitter of the run circles, fixed for each set


def member(row, endpoint):
    """Membership of a released case in a test set (pce2/panels.py:mask, as in derive.py)."""
    part, scenario = row["part"], row["scenario"]
    if endpoint == "main":
        return part == "main"
    if endpoint == "d4":
        return part in ("main", "stress") and scenario == "D4"
    return part in ("tight", "unseen")


def draw_runs(ax, endpoint, runs, order):
    """One row per method: every design run as an open circle, the mean as a diamond with its 95% t interval."""
    rng = np.random.default_rng(RUN_SEED[endpoint])
    values = {m: np.array([float(r[endpoint]) for r in runs if r["method"] == m]) for m in order}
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


def draw_cases(ax, side, endpoint, cases, control, contrast):
    """Ratio of the case means of FARS and of one compared method, with the count of cases by ratio in the strip.

    Returns the numbers of cases with a ratio below one and of all cases, after checking them against the released
    wins and losses of the contrast.
    """
    rows = [r for r in cases if member(r, endpoint)]
    x_all = np.array([float(r[control]) for r in rows])
    ratio = np.array([float(r[FARS]) for r in rows]) / x_all
    for size in "SML":
        pick = np.array([r["size"] == size for r in rows])
        for lower, color in ((True, ACCENT), (False, CONTEXT)):
            sel = pick & ((ratio < 1) == lower)
            ax.scatter(x_all[sel], ratio[sel], s=8, marker=SIZE_MARK[size], facecolors="none", edgecolors=color,
                       linewidths=0.6, zorder=3)
    for a in (ax, side):
        a.axhline(1.0, color=INK, lw=0.6, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 300)
    ax.set_ylim(0.1, 5.6)
    ax.set_yticks([0.125, 0.25, 0.5, 1, 2, 4])
    ax.set_yticklabels(["1/8", "1/4", "1/2", "1", "2", "4"])
    ax.minorticks_off()
    assert int(contrast["better"]) == int((ratio < 1).sum()) and int(contrast["worse"]) == int((ratio > 1).sum())
    counts, _ = np.histogram(np.clip(ratio, EDGES[0] * 1.001, EDGES[-1] * 0.999), bins=EDGES)
    centers = np.sqrt(EDGES[:-1] * EDGES[1:])
    for lo, hi, mid, n in zip(EDGES[:-1], EDGES[1:], centers, counts):
        if n:
            side.fill_betweenx([lo * 1.035, hi / 1.035], 0, n, color=ACCENT if mid < 1 else CONTEXT, linewidth=0,
                               zorder=3)
    side.set_xlim(0, counts.max() * 1.12)
    side.set_xticks([int(counts.max() // 10 * 10)] if counts.max() >= 10 else [int(counts.max())])
    side.tick_params(axis="y", which="both", left=False, labelleft=False)
    side.grid(axis="x", visible=False)
    side.set_xlabel("Cases", labelpad=2.0)
    side.xaxis.set_label_coords(0.5, -0.118)
    side.minorticks_off()
    return int((ratio < 1).sum()), len(rows)


def draw_ablation(ax, endpoints, arms, summary, per_run, spacing=0.26, seed=3):
    """One band per ablation: the mean change with its bootstrap 95% interval and the changes of the ten runs."""
    rng = np.random.default_rng(seed)
    offset = {e: spacing * (k - (len(endpoints) - 1) / 2) for k, e in enumerate(endpoints)}
    for i, (arm, _) in enumerate(arms):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#F4F4F4", zorder=0, linewidth=0)
        for e in endpoints:
            r = summary[(e, arm)]
            y = i + offset[e]
            v = np.array([float(x["change"]) for x in per_run if (x["panel"], x["arm"]) == (e, arm)])
            assert len(v) == 10, (e, arm)
            ax.scatter(v, y + rng.uniform(-0.055, 0.055, len(v)), s=6, marker=SET_MARK[e], facecolors="white",
                       edgecolors=tint(ACCENT, 0.4), linewidths=0.5, zorder=2)
            x, low, high = float(r["change"]), float(r["low"]), float(r["high"])
            ax.plot([low, high], [y, y], color=ACCENT, lw=1.3, solid_capstyle="butt", zorder=3)
            ax.scatter([x], [y], s=19, marker=SET_MARK[e], color=ACCENT, edgecolors="white", linewidths=0.6, zorder=4)
    ax.axvline(0, color=INK, lw=0.6, zorder=1)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([label for _, label in arms])
    ax.set_ylim(len(arms) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
