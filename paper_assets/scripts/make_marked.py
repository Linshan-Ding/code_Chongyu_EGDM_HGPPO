#!/usr/bin/env python3
"""Write main-marked.tex, the check copy of the manuscript in which the marked passages are blue.

    python paper_assets/scripts/make_marked.py            # from the code repository root
    python paper_assets/scripts/make_marked.py --check    # exit code 1 when the copy is missing or out of date
    python paper_assets/scripts/make_marked.py --paper ../my-paper

The manuscript wraps the statements and results that are unfavorable to the proposed method in \\marked{...}, so
that the authors can inspect them. main.tex defines \\marked as a command that prints its argument unchanged. The
check copy is main.tex with this one definition replaced by a blue one. Both documents read the same sections,
tables and figures. Run the script again after a change to main.tex, or apply the same change to both files;
check.py reports a copy that is out of date.

The copy is a root document of its own and does not read main.tex. Overleaf compiles every document of a project
with latexmk under the job name "output", and latexmk keeps the list of the files that the previous compile read.
If the copy read main.tex, a compile of main.tex directly after a compile of the copy would find every file of
this list unchanged, do nothing and leave the blue PDF in place. overleaf_check.py compiles the documents in every
order and reports a compile that latexmk skips.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

COPY = "main-marked.tex"
PLAIN = r"\newcommand{\marked}[1]{#1}"
BLUE = "\\usepackage{xcolor}\n\\DeclareRobustCommand{\\marked}[1]{\\textcolor{blue}{#1}}"
HEAD = (
    "% Check copy of the manuscript for the authors: main.tex with the passages of \\marked{...} printed in blue.\n"
    "% make_marked.py (paper_assets/scripts in the code repository) writes this file from main.tex. After a change to\n"
    "% main.tex, rerun the script or apply the same change here. On Overleaf, open this file and select Recompile.\n"
)


def check_copy_of(main_text: str) -> str:
    """The check copy that belongs to this text of main.tex."""
    lines = main_text.split("\n")
    hits = [i for i, line in enumerate(lines) if line.strip() == PLAIN]
    if len(hits) != 1:
        raise ValueError(f"main.tex holds {len(hits)} lines '{PLAIN}', expected exactly one")
    lines[hits[0]] = BLUE
    return HEAD + "\n".join(lines)


def default_paper() -> Path:
    """PAPER_ROOT, else the sibling checkout of the manuscript, else paper/ inside the code repository."""
    if os.environ.get("PAPER_ROOT"):
        return Path(os.environ["PAPER_ROOT"])
    repo = Path(__file__).resolve().parents[2]
    return next((c for c in (repo.parent / "latex_IEEE_Chongyu_FRAS_LLM", repo.parent / "latex_ieee_chongyu_egdm_hgppo", repo.parent / "paper", repo / "paper")
                 if (c / "main.tex").exists()), repo.parent / "paper")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", type=Path, default=default_paper(),
                    help="the manuscript folder (default: PAPER_ROOT, else the sibling checkout, else ./paper)")
    ap.add_argument("--check", action="store_true", help="write nothing; exit code 1 when the copy is out of date")
    args = ap.parse_args()
    paper = args.paper.resolve()
    if not (paper / "main.tex").exists():
        sys.exit(f"[FAIL] main.tex not found in {paper}: pass --paper <manuscript folder> or set PAPER_ROOT")
    try:
        want = check_copy_of((paper / "main.tex").read_text(encoding="utf-8"))
    except ValueError as e:
        sys.exit(f"[FAIL] {e}")
    target = paper / COPY
    have = target.read_text(encoding="utf-8") if target.exists() else None
    if have == want:
        print(f"[OK] {target} is up to date")
    elif args.check:
        sys.exit(f"[FAIL] {target} is {'missing' if have is None else 'out of date'}: rerun make_marked.py")
    else:
        target.write_text(want, encoding="utf-8")
        print(f"[OK] wrote {target}")


if __name__ == "__main__":
    main()
