#!/usr/bin/env python3
"""Compile every document of the manuscript folder the way Overleaf does, in one shared compile directory.

    python paper_assets/scripts/overleaf_check.py                 # manuscript: PAPER_ROOT, else ../paper, else ./paper
    python paper_assets/scripts/overleaf_check.py --paper ../my-paper --keep

Overleaf compiles whichever document is open in the editor, always under the job name "output" and in one
directory per project. Its compile service builds the command in services/clsi/app/js/LatexRunner.js
(github.com/overleaf/overleaf):

    latexmk -cd -jobname=output -auxdir=$COMPILE_DIR -outdir=$COMPILE_DIR -synctex=1 -interaction=batchmode -f -pdf
            $COMPILE_DIR/<document>

A local build gives every document its own job name, so three failures stay invisible there:

  * a document reads output.aux, output.out and the like as the previously compiled document left them (the .aux
    file of main.tex holds TikZ entries, which stop a document that does not load TikZ);
  * latexmk keeps the list of the files that the previous compile read. A document that the previous document
    reads with \\input is on that list, so latexmk finds nothing to do for it and the PDF of the previous document
    stays in place;
  * a file that git does not track never reaches Overleaf through the GitHub synchronisation.

The script copies the tracked files of the manuscript repository to a temporary folder and compiles the documents
there with the command above, in an order in which every document follows every other one. Every compile must
exit cleanly, run LaTeX at least once when the document differs from the previous one, leave no error and no
undefined reference or citation in output.log, and produce the page count of the local build. The TeX Live release
and the system LatexMk file are those of this machine, not Overleaf's.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def default_paper() -> Path:
    """PAPER_ROOT, else the sibling checkout ../paper, else paper/ inside the code repository."""
    if os.environ.get("PAPER_ROOT"):
        return Path(os.environ["PAPER_ROOT"])
    repo = Path(__file__).resolve().parents[2]
    return next((c for c in (repo.parent / "paper", repo / "paper") if (c / "main.tex").exists()), repo.parent / "paper")


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--paper", type=Path, default=default_paper(),
                help="the manuscript folder (default: PAPER_ROOT, else ../paper, else ./paper)")
ap.add_argument("--keep", action="store_true", help="keep the temporary folder (it is always kept after a failure)")
ap.add_argument("--timeout", type=int, default=600, help="seconds allowed for one compile (default: 600)")
args = ap.parse_args()
PAPER = args.paper.resolve()

for tool in ("git", "latexmk", "pdflatex"):
    if shutil.which(tool) is None:
        sys.exit(f"[FAIL] {tool} not found on PATH")
if not (PAPER / "main.tex").exists():
    sys.exit(f"[FAIL] main.tex not found in {PAPER}: pass --paper <manuscript folder> or set PAPER_ROOT")


def git_files(*flags: str) -> list[str]:
    r = subprocess.run(["git", "-C", str(PAPER), "ls-files", "-z", *flags], capture_output=True)
    if r.returncode != 0:
        sys.exit(f"[FAIL] {PAPER} is not a git repository: Overleaf receives the tracked files, so the check needs them")
    return [p for p in r.stdout.decode("utf-8").split("\0") if p]


tracked = [p for p in git_files() if (PAPER / p).is_file()]
untracked = git_files("--others", "--exclude-standard")
if untracked:
    print(f"[note] untracked, so absent on Overleaf and in this check: {', '.join(sorted(untracked))}")


def is_document(rel: str) -> bool:
    if not rel.endswith(".tex"):
        return False
    text = re.sub(r"(?<!\\)%.*", "", (PAPER / rel).read_text(encoding="utf-8", errors="replace"))
    return re.search(r"^\s*\\documentclass", text, re.M) is not None


docs = sorted((p for p in tracked if is_document(p)), key=lambda p: (p != "main.tex", p))   # main.tex first


def pages_of(pdf: Path) -> int | None:
    if not pdf.exists() or shutil.which("pdfinfo") is None:
        return None
    m = re.search(r"^Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout, re.M)
    return int(m.group(1)) if m else None


expected = {d: pages_of((PAPER / d).with_suffix(".pdf")) for d in docs}     # the local build, where it exists


def tour(n: int) -> list[int]:
    """Start at 0 and walk every ordered pair (i, j), i != j, exactly once (an Euler circuit)."""
    left = {i: [j for j in range(n) if j != i] for i in range(n)}
    stack, walk = [0], []
    while stack:
        if left[stack[-1]]:
            stack.append(left[stack[-1]].pop())
        else:
            walk.append(stack.pop())
    return walk[::-1]


work = Path(tempfile.mkdtemp(prefix="overleaf-check-"))
for rel in tracked:
    (work / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PAPER / rel, work / rel)

order = [docs[i] for i in tour(len(docs))]
print(f"documents: {', '.join(docs)}")
print(f"compile directory: {work} ({len(tracked)} tracked files), {len(order)} compiles")
failed, previous, started = 0, None, time.time()
for step, doc in enumerate(order, 1):
    cmd = ["latexmk", "-cd", "-jobname=output", f"-auxdir={work}", f"-outdir={work}", "-synctex=1",
           "-interaction=batchmode", "-f", "-pdf", str(work / doc)]
    t0 = time.time()
    try:
        # TeX breaks log lines at 79 characters, also inside the path of "Output written on": ask for whole lines
        r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, errors="replace", timeout=args.timeout,
                           env={**os.environ, "max_print_line": "10000"})
        code, out = r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        code, out = -1, ""
    log_file = work / "output.log"
    log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.exists() else ""
    faults = []
    if code != 0:
        faults.append("timed out" if code == -1 else f"latexmk exit code {code}")
    errors = re.findall(r"^!.*", log, re.M)
    if errors:
        faults.append(f"{len(errors)} errors, first: {errors[0].strip()}")
    undefined = re.findall(r"LaTeX Warning: (?:Reference|Citation) [^\n]*undefined|There were undefined references", log)
    if undefined:
        faults.append(f"{len(undefined)} undefined references or citations")
    written = re.search(r"Output written on .*?\((\d+) pages?", log, re.S)
    pages = int(written.group(1)) if written else None
    if pages is None:
        faults.append("no PDF written")
    elif expected[doc] is None:
        expected[doc] = pages                              # no local build: the first compile sets the count
    elif pages != expected[doc]:
        faults.append(f"{pages} pages, expected {expected[doc]}")
    runs = len(re.findall(r"Run number \d+ of rule", out))
    if runs == 0 and previous not in (None, doc):
        faults.append(f"latexmk found nothing to do, so output.pdf is still the PDF of {previous}")
    after = f"after {previous}" if previous else "first build"
    print(f"{step:3d}  {doc:32s} {'FAIL' if faults else 'ok':4s} {pages if pages is not None else '-':>3} pages "
          f"{runs} runs {time.time() - t0:5.1f} s  ({after})")
    for fault in faults:
        print(f"       {fault}")
    failed += bool(faults)
    previous = doc

total = time.time() - started
if failed:
    sys.exit(f"[FAIL] {failed} of {len(order)} compiles failed ({total:.0f} s); the folder is kept: {work}")
if args.keep:
    print(f"folder kept: {work}")
else:
    shutil.rmtree(work, ignore_errors=True)
print(f"[ALL OK] {len(order)} compiles in one directory under the job name output, "
      f"every document after every other one ({total:.0f} s)")
