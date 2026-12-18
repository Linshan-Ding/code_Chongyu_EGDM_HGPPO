#!/usr/bin/env python3
"""Positioning table of the literature review (tables/positioning.tex) from paper_assets/refs/positioning.json.

    python paper_assets/scripts/make_positioning.py            # from the code repository root

positioning.json lists the columns of the table (key and header) and the closest studies in table order. Each
study has a group heading, a citation key and one entry per column: a value (yes, partial, no, not stated) and
the evidence behind it, a quote from the publication's title or abstract. A check mark or a circle without
evidence stops the script, and so does a key that refs.bib does not contain, so the table cannot claim more than
its sources state. What a mark rests on (title or abstract) is said once, in the caption; the table carries no
mark for "not verified". The last row is this paper. Only the tabular is written: the section file wraps it in
the table float with its caption and label.

Two optional settings keep a table with many attributes within one column. A column may name a "block", and the
columns of one block then share a spanning heading. With "rotate": true at the top level, the column headers are
set vertically.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def default_paper() -> Path:
    if os.environ.get("PAPER_ROOT"):
        return Path(os.environ["PAPER_ROOT"])
    return next((c for c in (REPO.parent / "latex_IEEE_Chongyu_FRAS_LLM", REPO.parent / "latex_ieee_chongyu_egdm_hgppo", REPO.parent / "paper", REPO / "paper") if (c / "main.tex").exists()), REPO.parent / "paper")


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--paper", type=Path, default=default_paper())
ap.add_argument("--source", type=Path, default=REPO / "paper_assets" / "refs" / "positioning.json")
args = ap.parse_args()

SYMBOL = {"yes": r"\checkmark", "partial": r"$\circ$", "no": "", "not stated": ""}
data = json.loads(args.source.read_text(encoding="utf-8"))
columns = data["columns"]                                  # [{"key": "learning", "header": "Learning"}, ...]
bibtext = (args.paper / "refs.bib").read_text(encoding="utf-8")
bibkeys = set(re.findall(r"@\w+\{([^,\s]+),", bibtext))
main_tex = (args.paper / "main.tex").read_text(encoding="utf-8")
NATBIB = re.search(r"\\usepackage(?:\[[^\]]*\])?\{natbib\}", main_tex) is not None


def first_author(key: str) -> str:
    """Surname of the first author, for numeric citation styles (IEEEtran) that have no \\citet."""
    entry = re.search(r"@\w+\{" + re.escape(key) + r",(.*?)\n\}", bibtext, re.S)
    names = re.search(r"author\s*=\s*\{(.*?)\},\s*\n", entry.group(1), re.S) if entry else None
    first = names.group(1).split(" and ")[0].strip() if names else key
    surname = first.split(",")[0] if "," in first else first.split()[-1]
    return surname.replace("{", "").replace("}", "").strip()


def cite(key: str) -> str:
    return rf"\citet{{{key}}}" if NATBIB else rf"{first_author(key)}~\cite{{{key}}}"
problems, body, group = [], [], None
for study in data["studies"]:
    key = study["citekey"]
    if key not in bibkeys:
        problems.append(f"{key}: not in refs.bib")
    if study.get("group") != group:
        group = study.get("group")
        if body:
            body.append(r"\midrule")
        if group:
            body.append(rf"\multicolumn{{{len(columns) + 1}}}{{@{{}}l}}{{\textit{{{group}}}}} \\")
    cells = []
    for col in columns:
        entry = study["attributes"].get(col["key"], {"value": "not stated"})
        value = entry.get("value", "not stated")
        if value not in SYMBOL:
            problems.append(f"{key}.{col['key']}: unknown value {value!r} (yes, partial, no, not stated)")
        elif value in ("yes", "partial") and not entry.get("evidence", "").strip():
            problems.append(f"{key}.{col['key']}: {value} without evidence -- quote the title or abstract it rests on")
        cells.append(SYMBOL.get(value, ""))
    body.append(cite(key) + " & " + " & ".join(cells) + r" \\")
if problems:
    sys.exit("[FAIL] positioning.json:\n  " + "\n  ".join(problems))
body += [r"\midrule", "This paper & " + " & ".join([r"\checkmark"] * len(columns)) + r" \\"]
main = main_tex
cas = re.search(r"\\documentclass(?:\[[^\]]*\])?\{cas-", main) is not None
opening = (r"\begin{tabular*}{\tblwidth}{@{}L" + "C" * len(columns) + "@{}}") if cas else (r"\begin{tabular}{@{}l" + "c" * len(columns) + "@{}}")
if data.get("rotate"):
    header = "Study & " + " & ".join(r"\rotatebox{90}{\shortstack[l]{" + c["header"] + "}}" for c in columns) + r" \\"
else:
    header = "Study & " + " & ".join(r"\shortstack{" + c["header"] + "}" for c in columns) + r" \\"
spans = []                                                  # [block, first column, last column], columns counted from 2
for i, c in enumerate(columns, 2):
    if spans and spans[-1][0] == c.get("block"):
        spans[-1][2] = i
    else:
        spans.append([c.get("block"), i, i])
blocks = []
if any(b for b, _, _ in spans):
    blocks = [" & " + " & ".join(rf"\multicolumn{{{z - a + 1}}}{{c}}{{{b or ''}}}" for b, a, z in spans) + r" \\",
              " ".join(rf"\cmidrule(lr){{{a}-{z}}}" for b, a, z in spans if b)]
out = args.paper / "tables" / "positioning.tex"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(["% generated by make_positioning.py from paper_assets/refs/positioning.json -- do not edit by hand",
                          opening, r"\toprule", *blocks, header, r"\midrule", *body, r"\bottomrule",
                          r"\end{tabular*}" if cas else r"\end{tabular}"]) + "\n", encoding="utf-8")
print(f"[OK] {out}: {len(data['studies'])} studies x {len(columns)} attributes, every mark carries its evidence")
