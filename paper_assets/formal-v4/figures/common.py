"""Shared inputs of the data figures: paths, method names and the style contract (scifig_style.py)."""
import csv
from pathlib import Path

import matplotlib as mpl

from scifig_style import CYCLE, MM, OI, use_scifig  # noqa: F401

REPO = Path(__file__).resolve().parents[3]
PAPER_OUT = REPO / "outputs" / "paper"
FORMAL = REPO / "outputs" / "formal-v4" / "formal"
DERIVED = REPO / "paper_assets" / "formal-v4" / "derived"
COL1, COL2 = 88.0, 181.0            # IEEE column and page widths (88.9 mm, 181.8 mm) less a small margin

PCE = "fixed-pooled"
NAME = {PCE: "PCE", "always": "PCE+LLM", "adaptive": "PCE+gated", "random-workflow": "PCE+random",
        "eoh": "EoH", "evodr": "EvoDR", "Graph-Residual": "Graph-Residual", "Urgent-ATC": "Urgent-ATC",
        "Periodic-ATC": "Periodic-ATC", "RH-ALNS": "RH-ALNS", "RH-MILP": "RH-MILP"}
STYLE = {PCE: CYCLE[0], "always": CYCLE[1], "adaptive": CYCLE[2], "random-workflow": CYCLE[3],
         "eoh": CYCLE[4], "evodr": CYCLE[5]}


def setup(width_mm, height_mm):
    use_scifig(width_mm, height_mm)
    # Liberation Serif is metric-compatible with Times New Roman and embeds as TrueType
    mpl.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "STIXGeneral"]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
