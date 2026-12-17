"""Shared inputs of the data figures: paths, method names, colors and the style contract (scifig_style.py)."""
import csv
from pathlib import Path

import matplotlib as mpl

from scifig_style import CYCLE, MM, OI, use_scifig  # noqa: F401
from scifig_style import save as _save

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
DERIVED = REPO / "paper_assets" / "derived"
COL1, COL2 = 88.0, 181.0            # IEEE column and page widths (88.9 mm, 181.8 mm) less a small margin

FARS = "pce-no-replacement-no-wait"
CONTROLS = ("pce-revised", "pce-random-cases", "eoh", "random-edits", "gphh-10x", "pce-single-agent")
NAME = {FARS: "FARS", "pce-revised": "PCE-R", "pce-random-cases": "PCE-RC", "eoh": "EoH", "random-edits": "RE",
        "gphh-10x": "GPHH-10×", "pce-single-agent": "PCE-SA"}
SETS = ("main", "d4", "generalisation")
REPORTED = ("main", "generalisation")    # the sets of the manuscript; the D4 set is drawn for the supplement (plot_dfour.py)
SET_NAME = {"main": "Main set", "d4": "D4 set", "generalisation": "Generalization set"}
SET_MARK = {"main": "o", "d4": "s", "generalisation": "^"}

# One color system for every data figure: a single accent hue on neutral grays.
#   accent    FARS, the one series that every figure is about, and the contrasts in which FARS is lower
#   context   the compared methods, always named by a row label, a panel title or a direct label
#   ramp      ordered levels (sizes S, M, L), one hue from light to dark, always with a marker shape as well
#   muted     secondary text inside a panel, darker than the context marks so that 7.5 pt labels stay legible
# Checked with the palette validator of the dataviz skill: the size ramp passes the ordinal checks, and the accent
# against the context gray has a color difference of 17.0 for normal vision and at least 12.9 under the simulated
# color-vision deficiencies. The gray is a deliberate neutral, so the chroma floor of categorical palettes does not
# apply to it. It is lighter than the accent, so FARS remains the darker series in grayscale print.
ACCENT = OI["blue"]
ACCENT_DARK = "#0B3C5D"
CONTEXT = "#8C8C8C"
CONTEXT_LIGHT = "#CDCDCD"
MUTED = "#5F5F5F"
INK = "#1A1A1A"
SIZE_COLOR = {"S": OI["sky"], "M": OI["blue"], "L": ACCENT_DARK}
SIZE_MARK = {"S": "o", "M": "s", "L": "^"}


def setup(width_mm, height_mm):
    use_scifig(width_mm, height_mm)
    # Liberation Serif is metric-compatible with Times New Roman and embeds as TrueType
    mpl.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "STIXGeneral"]
    mpl.rcParams.update({"grid.color": "#D9D9D9", "grid.linewidth": 0.35, "axes.edgecolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.2,
                         "ytick.major.size": 2.2, "xtick.minor.size": 1.3, "ytick.minor.size": 1.3,
                         "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "hatch.linewidth": 0.4})


def save(fig, stem, pad_mm=0.5, rounds=8):
    """Fit the subplot grid to the canvas, check the size and save through the style contract.

    The manuscript includes every figure at its natural size, so a figure has to be exactly as wide as its canvas,
    which is the column width (COL1) or the page width (COL2). The outer edges of the subplot grid are moved until
    every drawn element lies inside the canvas with a margin of pad_mm. Labels placed outside the axes in axes
    fractions shrink with the axes, so the fit is repeated until it is stable.
    """
    w, h = fig.get_size_inches()
    pad = pad_mm * MM
    for _ in range(rounds):
        fig.canvas.draw()
        box = fig.get_tightbbox(fig.canvas.get_renderer())
        off = (pad - box.x0, box.x1 - (w - pad), pad - box.y0, box.y1 - (h - pad))
        if max(abs(v) for v in off) < 0.02 * MM:
            break
        sp = fig.subplotpars
        fig.subplots_adjust(left=sp.left + off[0] / w, right=sp.right - off[1] / w,
                            bottom=sp.bottom + off[2] / h, top=sp.top - off[3] / h)
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    if box.width > w - 2 * pad + 0.1 * MM or box.height > h - 2 * pad + 0.1 * MM:
        raise SystemExit(f"{stem}: drawn size {box.width / MM:.1f} x {box.height / MM:.1f} mm does not fit the canvas "
                         f"{w / MM:.1f} x {h / MM:.1f} mm")
    _save(fig, stem)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def tint(color, amount):
    """Blend a hex color with white; amount 0 keeps the color, 1 gives white."""
    c = mpl.colors.to_rgb(color)
    return tuple(1 - (1 - x) * (1 - amount) for x in c)


def method_order():
    """FARS and the six compared methods, sorted by their mean on the main set as in the table of means."""
    rows = [r for r in read_csv(DERIVED / "ranking.csv") if r["panel"] == "main"]
    order = [r["method"] for r in sorted(rows, key=lambda r: int(r["rank"]))]
    assert order[0] == FARS and set(order) == {FARS, *CONTROLS}
    return order


def method_color(method):
    return ACCENT if method == FARS else CONTEXT


def panel_label(ax, text, loc="upper left", **kw):
    """Panel tag such as "(a) Main set" inside the frame, on a white backing that masks the grid."""
    x, ha = (0.025, "left") if "left" in loc else (0.975, "right")
    y, va = (0.965, "top") if "upper" in loc else (0.035, "bottom")
    return ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=8, zorder=6,
                   bbox=dict(facecolor="white", edgecolor="none", pad=1.2), **kw)
