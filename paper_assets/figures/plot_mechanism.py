"""Fig. 5: conditional children of PCE. (a) The conditional children that reached confirmation, by their paired
difference to the incumbent and to their unconditional twin on the confirmation cases. (b) The admitted children that
lost to their twin in confirmation: difference to the twin on the confirmation cases and, from the offline replay
(scripts/twin_replay.py), on the selection panel with its 95% bootstrap interval. (c) Share of the decisions of these
children at which their new condition was on, on the confirmation cases and on the selection cases."""
import matplotlib.pyplot as plt
import numpy as np

from common import COL2, COLOR, DERIVED, MAN, OI, PCE, PCET, SEED_NAME, read_csv, setup, tint
from scifig_style import save_exact

EPS = 1e-8
BAND = 1.9          # rows left free below the last pair in (b) and (c): the legend of (b) sits there, clear of every interval
setup(COL2, 58)
cand = read_csv(MAN / "conditional-candidates.csv")
eligible = read_csv(DERIVED / "eligible-h-vs-u.csv")
deployed = read_csv(DERIVED / "deployed-lineage.csv")[-1]["h"]
GROUP = {"tied": OI["blue"], "worse": OI["orange"], "better": OI["green"]}


def group(du):
    return "better" if du < -EPS else ("tied" if abs(du) <= EPS else "worse")


fig, axes = plt.subplots(1, 3, layout="constrained", gridspec_kw={"width_ratios": [1.2, 1.05, 0.9]})
fig.get_layout_engine().set(w_pad=0.02, wspace=0.05)

# (a) every confirmed conditional child of PCE
ax = axes[0]
ax.axvspan(-2.0, 0, color=tint(COLOR[PCE], 0.86), lw=0, zorder=0)
ax.fill_between([-2.0, 0], -5.4, 0, color=tint(COLOR[PCET], 0.75), lw=0, zorder=0)
for r in cand:
    x, y = float(r["pooled_h_minus_i_minutes"]), float(r["pooled_h_minus_u_minutes"])
    if abs(x) <= EPS:
        style = dict(marker="s", mfc="white", mec="0.45")
    elif x > EPS:
        style = dict(marker="o", mfc="0.75", mec="0.45")
    else:
        style = dict(marker="o", mfc=GROUP[group(y)], mec="black")
    ax.plot(x, y, ls="none", ms=3.4, mew=0.5, zorder=3, **style)
    if r["promotion_winner"] == r["h"]:
        ax.plot(x, y, ls="none", marker="o", ms=6.6, mfc="none", mec="black", mew=0.7, zorder=4)
    if r["h"] == deployed:
        ax.plot(x, y, ls="none", marker="*", ms=9, mfc=COLOR[PCE], mec="black", mew=0.5, zorder=5)
ax.axhline(0, color="black", lw=0.5, zorder=1)
ax.axvline(0, color="black", lw=0.5, zorder=1)
ax.set_xlim(-2.0, 3.6)
ax.set_ylim(-5.4, 3.6)
ax.set_xlabel(r"$\Delta(P^{\mathrm{c}},P^\star)$ on confirmation cases (min)")
ax.set_ylabel(r"$\Delta(P^{\mathrm{c}},P^{\mathrm{u}})$ on confirmation cases (min)")
ax.text(-1.93, 3.35, "Admitted\nby PCE", ha="left", va="top", fontsize=7, color=COLOR[PCE])
ax.text(-1.93, -5.2, "Also admitted\nby PCE-T", ha="left", va="bottom", fontsize=7, color=COLOR[PCET])
handles = [plt.Line2D([], [], ls="none", marker="o", ms=3.4, mfc=GROUP[g], mec="black", mew=0.5, label=lab)
           for g, lab in (("tied", "Ties twin"), ("worse", "Loses to twin"), ("better", "Beats twin"))]
handles += [plt.Line2D([], [], ls="none", marker="s", ms=3.4, mfc="white", mec="0.45", mew=0.5, label="Never on"),
            plt.Line2D([], [], ls="none", marker="o", ms=3.4, mfc="0.75", mec="0.45", mew=0.5, label="Rejected"),
            plt.Line2D([], [], ls="none", marker="o", ms=6.6, mfc="none", mec="black", mew=0.7, label="Promoted"),
            plt.Line2D([], [], ls="none", marker="*", ms=9, mfc=COLOR[PCE], mec="black", mew=0.5, label="Deployed")]
ax.legend(handles=handles, loc="lower right", fontsize=7, handletextpad=0.1, borderaxespad=0.3, labelspacing=0.25,
          frameon=True, framealpha=1.0, edgecolor="0.6", fancybox=False)
ax.grid(False)
ax.set_title("(a)", loc="left", fontsize=8, pad=2)

# (b) the children that lost to their twin in confirmation: twin difference on short and on full-size cases
twin = {(r["pair"], r["panel"]): r for r in read_csv(DERIVED / "twin-summary.csv") if r["scope"] == "all"}
worse = sorted((r for r in eligible if r["group"] == "worse"), key=lambda r: (int(r["design_seed"]), int(r["generation"])))
names = [f"{SEED_NAME[int(r['design_seed'])]}/{r['generation']}" for r in worse]
terms = [tuple(sorted(r["condition"].replace("- ", "-").replace("+ ", "").split())) for r in worse]   # a condition as a set of signed features
marks = [(r"$^\dagger$" if terms.count(t) > 1 else "") + (r" $\star$" if r["h"] == deployed else "") for r, t in zip(worse, terms)]
assert len({t for t in terms if terms.count(t) > 1}) <= 1, "one mark stands for one shared condition"
y = np.arange(len(worse))
ax = axes[1]
ax.plot([0, 0], [-0.5, len(worse) - 0.5], color="black", lw=0.5, zorder=1)      # the zero line stops above the legend band
for i, (r, name) in enumerate(zip(worse, names)):
    t, c = twin[name, "selection"], twin[name, "confirmation"]
    lo, hi, mid = float(t["ci95_low"]), float(t["ci95_high"]), float(t["h_minus_u"])
    ax.plot([lo, hi], [i, i], color=GROUP["worse"], lw=1.3, solid_capstyle="butt", zorder=3)
    ax.plot(float(c["h_minus_u"]), i, ls="none", marker="o", ms=3.6, mfc="white", mec="black", mew=0.6, zorder=4)
    ax.plot(mid, i, ls="none", marker="o", ms=3.6, mfc=GROUP["worse"], mec="black", mew=0.5, zorder=5)
ax.set_yticks(y, [n + m for n, m in zip(names, marks)])     # dagger: pairs that added one and the same condition; star: deployed
ax.set_ylim(len(worse) - 0.5 + BAND, -0.5)
ax.set_xlabel(r"$\Delta(P^{\mathrm{c}},P^{\mathrm{u}})$ (min)")
ax.grid(axis="y", visible=False)
handles = [plt.Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec="black", mew=0.6, label="Confirmation, 8 short cases"),
           plt.Line2D([], [], color=GROUP["worse"], lw=1.3, marker="o", ms=3.6, mfc=GROUP["worse"], mec="black", mew=0.5,
                      label="Selection, 144 cases, 95% CI")]
ax.legend(handles=handles, loc="lower center", fontsize=7, handletextpad=0.4, borderaxespad=0.3, labelspacing=0.25,
          handlelength=1.4, frameon=True, framealpha=1.0, edgecolor="0.6", fancybox=False)
ax.set_title("(b)", loc="left", fontsize=8, pad=2)

# (c) share of the decisions at which the new condition is on
ax = axes[2]
for i, name in enumerate(names):
    t, c = float(twin[name, "selection"]["on_pct"]), float(twin[name, "confirmation"]["on_pct"])
    ax.plot([c, t], [i, i], color="0.45", lw=0.8, zorder=2)
    ax.plot(c, i, ls="none", marker="o", ms=3.6, mfc="white", mec="black", mew=0.6, zorder=4)
    ax.plot(t, i, ls="none", marker="o", ms=3.6, mfc=GROUP["worse"], mec="black", mew=0.5, zorder=5)
ax.set_yticks(y, [""] * len(y))
ax.set_ylim(len(worse) - 0.5 + BAND, -0.5)
ax.set_xlim(-4, 104)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("New condition on (% of decisions)")
ax.grid(axis="y", visible=False)
ax.set_title("(c)", loc="left", fontsize=8, pad=2)
save_exact(fig, "fig-mechanism")
