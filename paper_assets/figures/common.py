"""Shared inputs of the data figures: paths, method names, colors and the style contract (scifig_style.py)."""
import csv
from pathlib import Path

import matplotlib as mpl

from scifig_style import CYCLE, MM, OI, use_scifig  # noqa: F401

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
DERIVED = REPO / "paper_assets" / "derived"
COL1, COL2 = 88.0, 181.0            # IEEE column and page widths (88.9 mm, 181.8 mm) less a small margin

FARS = "pce-no-replacement-no-wait"
CONTROLS = ("pce-revised", "pce-random-cases", "eoh", "random-edits", "gphh-10x", "pce-single-agent")
NAME = {FARS: "FARS", "pce-revised": "PCE-R", "pce-random-cases": "PCE-RC", "eoh": "EoH", "random-edits": "RE",
        "gphh-10x": "GPHH-10×", "pce-single-agent": "PCE-SA"}
SETS = ("main", "d4", "generalisation")
SET_NAME = {"main": "Main set", "d4": "D4 set", "generalisation": "Generalization set"}
SET_COLOR = {"main": OI["blue"], "d4": OI["vermilion"], "generalisation": OI["green"]}
SET_MARK = {"main": "o", "d4": "s", "generalisation": "^"}
SIZE_COLOR = {"S": OI["sky"], "M": OI["blue"], "L": "#0B3C5D"}
SIZE_MARK = {"S": "o", "M": "s", "L": "^"}


def setup(width_mm, height_mm):
    use_scifig(width_mm, height_mm)
    # Liberation Serif is metric-compatible with Times New Roman and embeds as TrueType
    mpl.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "STIXGeneral"]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def tint(color, amount):
    """Blend a hex color with white; amount 0 keeps the color, 1 gives white."""
    c = mpl.colors.to_rgb(color)
    return tuple(1 - (1 - x) * (1 - amount) for x in c)
