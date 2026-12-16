"""Shared inputs of the data figures: paths, method names, colors and the style contract (scifig_style.py)."""
import csv
from pathlib import Path

import matplotlib as mpl

from scifig_style import CYCLE, MM, OI, use_scifig  # noqa: F401

REPO = Path(__file__).resolve().parents[2]
MAN = REPO / "outputs" / "manuscript"
ABL = REPO / "outputs" / "pce-ablation-v1"
DERIVED = REPO / "paper_assets" / "derived"
COL1, COL2 = 88.0, 181.0            # IEEE column and page widths (88.9 mm, 181.8 mm) less a small margin

PCE, PCET, PCEU, LLM = "pce-incumbent-only", "fixed-pooled", "pce-u-only", "always"
ARMS = (PCE, PCET, PCEU)
BASELINES = ("eoh", "evodr", "Urgent-ATC", "Graph-Residual", "Periodic-ATC", "RH-ALNS", "RH-MILP")
NAME = {PCE: "PCE", PCET: "PCE-T", PCEU: "PCE-U", LLM: "PCE-T+LLM", "eoh": "EoH", "evodr": "EvoDR",
        "Graph-Residual": "Graph-Residual", "Urgent-ATC": "Urgent-ATC", "Periodic-ATC": "Periodic-ATC",
        "RH-ALNS": "RH-ALNS", "RH-MILP": "RH-MILP"}
# One color per method in every figure; PCE is vermilion throughout.
COLOR = {PCE: OI["vermilion"], PCET: OI["blue"], PCEU: OI["green"], LLM: OI["orange"], "eoh": OI["purple"],
         "evodr": OI["gray"]}
LINE = {PCE: "-", PCET: "--", PCEU: ":", LLM: "-.", "eoh": (0, (4, 1.5)), "evodr": (0, (1, 1))}
MARK = {PCE: "o", PCET: "s", PCEU: "^", LLM: "D", "eoh": "x", "evodr": "+"}
SEEDS = (101, 211, 307)
SEED_NAME = {101: "A", 211: "B", 307: "C"}
SEED_LINE = {101: "-", 211: "--", 307: ":"}
SIZE_COLOR = {"S": OI["sky"], "M": OI["blue"], "L": "#0B3C5D"}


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
