"""Fig. 7: conditional children. (a) The conditional children of PCE that reached confirmation, by their paired
difference to the incumbent and to their unconditional twin on the confirmation cases. (b) The admitted children
whose twin was also archived: difference to the twin on the confirmation cases and on the selection panel.
(c) Conditional children of PCE-T and PCE at each stage of a round."""
import matplotlib.pyplot as plt
import numpy as np

from common import COL2, COLOR, DERIVED, MAN, OI, PCE, PCET, read_csv, setup, tint
from scifig_style import save_exact

EPS = 1e-8
setup(COL2, 64)
cand = read_csv(MAN / "conditional-candidates.csv")
eligible = read_csv(DERIVED / "eligible-h-vs-u.csv")
arms = {r["arm"]: r for r in read_csv(DERIVED / "mechanism-arms.csv")}
deployed = read_csv(DERIVED / "deployed-lineage.csv")[-1]["h"]
GROUP = {"tied": OI["blue"], "worse": OI["orange"], "better": OI["green"]}


def group(du):
    return "better" if du < -EPS else ("tied" if abs(du) <= EPS else "worse")


fig, axes = plt.subplots(1, 3, layout="constrained", gridspec_kw={"width_ratios": [1.25, 1.0, 1.05]})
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

# (b) admitted children of PCE with an archived twin: confirmation versus selection panel
ax = axes[1]
pairs = [(float(r["confirmation_h_minus_u"]), float(r["selection_h_minus_u"]), r["group"], r["h"])
         for r in eligible if r["selection_h_minus_u"] != ""]
tied_zero = [p for p in pairs if p[2] == "tied" and abs(p[1]) <= EPS]
for conf, sel, g, h in pairs:
    if (conf, sel, g, h) in tied_zero:
        continue
    ax.plot([0, 1], [conf, sel], color=GROUP[g], lw=0.8, marker="o", ms=3.0, mfc="white", mec=GROUP[g], mew=0.7,
            zorder=3)
    if h == deployed:
        ax.plot(1, sel, ls="none", marker="*", ms=9, mfc=COLOR[PCE], mec="black", mew=0.5, zorder=5)
        ax.plot(0, conf, ls="none", marker="*", ms=9, mfc=COLOR[PCE], mec="black", mew=0.5, zorder=5)
ax.plot([0, 1], [0, 0], color=GROUP["tied"], lw=2.2, marker="o", ms=4.4, mfc=GROUP["tied"], mec="black", mew=0.5,
        zorder=4)
ax.text(0.64, 2.02, f"Thick line: {len(tied_zero)} children tie\nwith their twin in both", ha="center", va="top",
        fontsize=7, bbox=dict(facecolor="white", edgecolor="none", pad=1.0), zorder=6)
ax.axhline(0, color="black", lw=0.5, zorder=1)
ax.set_xticks([0, 1], ["Confirmation\n8 short cases", "Selection\n144 full-size cases"])
ax.set_xlim(-0.35, 1.35)
ax.set_ylim(-2.6, 2.15)
ax.set_ylabel(r"$\Delta(P^{\mathrm{c}},P^{\mathrm{u}})$ (min)")
ax.grid(axis="x", visible=False)
ax.set_title("(b)", loc="left", fontsize=8, pad=2)

# (c) conditional children per stage
ax = axes[2]
stages = [("Confirmed", "h_confirmed"), ("Beat incumbent", "h_beat_incumbent"), ("Admitted", "h_eligible"),
          ("Became incumbent", "incumbent_changes_h")]
y = np.arange(len(stages))
for k, (arm, off) in enumerate(((PCET, -0.19), (PCE, 0.19))):
    vals = [int(arms[arm][f]) for _, f in stages]
    ax.barh(y + off, vals, height=0.36, color=COLOR[arm], edgecolor="black", lw=0.4, label={PCE: "PCE", PCET: "PCE-T"}[arm],
            zorder=3)
    for yy, v in zip(y + off, vals):
        ax.text(v + 1.2, yy, str(v), va="center", ha="left", fontsize=7)
ax.set_yticks(y, [s for s, _ in stages])
ax.set_ylim(len(stages) - 0.45, -0.55)
ax.set_xlim(0, 92)
ax.set_xlabel("Conditional children (three runs)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=7, handlelength=1.2, borderaxespad=0.3, frameon=True, framealpha=1.0,
          edgecolor="none", fancybox=False)
ax.set_title("(c)", loc="left", fontsize=8, pad=2)
save_exact(fig, "fig-mechanism")
