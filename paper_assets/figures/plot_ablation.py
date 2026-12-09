"""Fig. 6: effect of the confirmation rule. (a) Test mean of the program frozen from each design run;
(b) paired difference of PCE from PCE-T and PCE-U on the test panel, pooled over the three runs and per run."""
import matplotlib.pyplot as plt
import numpy as np

from common import ABL, COL1, COLOR, DERIVED, MAN, NAME, PCE, PCET, PCEU, SEED_NAME, SEEDS, read_csv, setup
from scifig_style import save_exact

setup(COL1, 60)
runs = {(r["method"], int(r["design_seed"])): float(r["mean_tardiness"])
        for r in read_csv(MAN / "by-seed.csv") if r["panel"] == "blind"}
first = {int(r["design_seed"]): float(r["mean_tardiness"]) for r in read_csv(DERIVED / "seed-means.csv")
         if r["study"] == "formal-v4" and r["panel"] == "blind" and r["method"] == PCET}
deployed = {r["method"]: float(r["mean_tardiness"]) for r in read_csv(MAN / "deployment-ranking.csv") if r["panel"] == "blind"}
contrast = {(r["method_a"], r["method_b"]): r for r in read_csv(MAN / "paired-contrasts.csv")}
per_run = {(r["method_a"], r["method_b"], int(r["design_seed"])): float(r["a_minus_b_minutes"])
           for r in read_csv(ABL / "blind" / "paired-contrasts-by-seed.csv")}
MARKER = {101: "o", 211: "s", 307: "^"}

fig, (ax1, ax2) = plt.subplots(2, 1, layout="constrained", gridspec_kw={"height_ratios": [4, 2.6]})
fig.get_layout_engine().set(h_pad=0.03, hspace=0.06)
rows = [(NAME[PCE], COLOR[PCE], {s: runs[PCE, s] for s in SEEDS}, deployed[PCE]),
        (NAME[PCET], COLOR[PCET], {s: runs[PCET, s] for s in SEEDS}, deployed[PCET]),
        (NAME[PCEU], COLOR[PCEU], {s: runs[PCEU, s] for s in SEEDS}, deployed[PCEU]),
        (NAME[PCET] + " (first study)", "0.45", first, None)]
for y, (label, color, vals, dep) in enumerate(rows):
    m = np.mean(list(vals.values()))
    ax1.plot([min(vals.values()), max(vals.values())], [y, y], color=color, lw=0.8, zorder=2)
    ax1.plot([m, m], [y - 0.24, y + 0.24], color=color, lw=1.6, zorder=3)
    for s, v in vals.items():
        is_dep = dep is not None and abs(v - dep) < 1e-9
        ax1.plot(v, y, marker=MARKER[s], ms=4.2, mfc=color if is_dep else "white", mec=color, mew=0.9, ls="none", zorder=4)
    ax1.text(231.62, y, f"{m:.2f}", ha="right", va="center", fontsize=7, color="black",    # three-run mean, at the right edge
             bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
first_dep = min(first, key=lambda s: first[s])
ax1.plot(first[first_dep], 3, marker=MARKER[first_dep], ms=4.2, mfc="0.45", mec="0.45", mew=0.9, ls="none", zorder=5)
ax1.set_yticks(range(len(rows)), [r[0] for r in rows])
ax1.set_ylim(len(rows) - 0.45, -0.55)
ax1.set_xlim(224.8, 231.75)
ax1.set_xticks(range(225, 232))
ax1.set_xlabel("Test mean tardiness of the frozen program (min)")
ax1.grid(axis="y", visible=False)
ax1.set_title("(a)", loc="left", fontsize=8, pad=2)
handles = [plt.Line2D([], [], marker=MARKER[s], ms=4.2, mfc="white", mec="0.3", mew=0.9, ls="none", label=f"Run {SEED_NAME[s]}")
           for s in SEEDS]
handles.append(plt.Line2D([], [], marker="o", ms=4.2, mfc="0.3", mec="0.3", ls="none", label="Deployed"))
fig.legend(handles=handles, loc="outside upper center", ncol=4, handletextpad=0.3, columnspacing=1.2)

pairs = [(f"{NAME[PCE]} $-$ {NAME[PCET]}", PCET, -1), (f"{NAME[PCE]} $-$ {NAME[PCEU]}", PCEU, 1)]
for y, (label, other, sign) in enumerate(pairs):
    key = (PCET, PCE) if other == PCET else (PCE, PCEU)
    c = contrast[key]
    est = sign * float(c["a_minus_b_minutes"])
    lo, hi = sorted((sign * float(c["ci95_low"]), sign * float(c["ci95_high"])))
    ax2.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="o", ms=4.2, color=COLOR[PCE], ecolor=COLOR[PCE],
                 elinewidth=1.0, capsize=2.5, zorder=4)
    for s in SEEDS:
        ax2.plot(sign * per_run[key[0], key[1], s], y + 0.3, marker=MARKER[s], ms=3.4, mfc="white", mec="0.3", mew=0.7,
                 ls="none", zorder=3)
ax2.axvline(0, color="black", lw=0.6, zorder=1)
ax2.set_yticks(range(len(pairs)), [p[0] for p in pairs])
ax2.set_ylim(1.65, -0.45)
ax2.set_xlim(-3.4, 1.2)
ax2.set_xlabel("Paired difference on the test panel (min)")
ax2.grid(axis="y", visible=False)
ax2.set_title("(b)", loc="left", fontsize=8, pad=2)
save_exact(fig, "fig-ablation")
