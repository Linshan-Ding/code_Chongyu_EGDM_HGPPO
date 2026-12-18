#!/usr/bin/env python3
"""Render Title_Page.tex and Cover_Letter.tex from paper/submission.yaml, compile, clean.

    python paper_assets/scripts/make_submission.py            # renders + compiles (from the code repository root)
    python paper_assets/scripts/make_submission.py --no-pdf   # renders only
    python paper_assets/scripts/make_submission.py --paper ../my-paper

Single source of truth: submission.yaml holds every author fact; the title comes
from main.tex; numbers in the letter come from macros/results.tex; the journal-fit
citations come from refs.bib. Nothing about authors is typed twice.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent                                   # paper_assets/
TPL = ASSETS / "templates"


def default_paper() -> Path:
    """PAPER_ROOT, else the sibling checkout ../paper, else paper/ inside the code repository."""
    if os.environ.get("PAPER_ROOT"):
        return Path(os.environ["PAPER_ROOT"])
    repo = ASSETS.parent.parent
    return next((c for c in (repo.parent / "latex_IEEE_Chongyu_FRAS_LLM", repo.parent / "latex_ieee_chongyu_egdm_hgppo", repo.parent / "paper", repo / "paper")
                 if (c / "main.tex").exists()), repo.parent / "paper")


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--paper", type=Path, default=default_paper(), help="the manuscript folder (default: PAPER_ROOT, else ../paper, else ./paper)")
ap.add_argument("--no-pdf", action="store_true", help="render .tex only")
args = ap.parse_args()
PAPER = args.paper.resolve()
OUT = PAPER / "submission"
for need in ("main.tex", "submission.yaml", "refs.bib"):
    if not (PAPER / need).exists():
        sys.exit(f"[FAIL] {need} not found in {PAPER}: pass --paper <manuscript folder> or set PAPER_ROOT")

# ---------------------------------------------------------------- helpers
ESC = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
       "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def esc(s: str) -> str:
    """Escape LaTeX specials in plain text. What is already TeX passes through untouched: a result
    macro (\\ImpvOverBest{}) and an escaped special (\\&, \\%), so "R \\& D" and "R & D" print alike."""
    out, i = [], 0
    for m in re.finditer(r"\\[A-Za-z]+\{\}|\\[&%$#_{}]", s):
        out.append("".join(ESC.get(c, c) for c in s[i:m.start()])); out.append(m.group(0)); i = m.end()
    out.append("".join(ESC.get(c, c) for c in s[i:]))
    return "".join(out)


def fill(template: str, mapping: dict) -> str:
    for k, v in mapping.items():
        template = template.replace(f"<<{k}>>", v)
    left = re.findall(r"<<[a-z_]+>>", template)
    if left:
        sys.exit(f"[FAIL] unfilled slots {sorted(set(left))}")
    return template


def aux_guard(document: str) -> str:
    """The preamble lines with which a document discards the .aux file of another one. Overleaf compiles every
    document of a project under the job name "output", so the documents share that file there."""
    return (TPL / "aux-guard.tpl.tex").read_text(encoding="utf-8").replace("<<document>>", document).rstrip("\n")


def braced(text: str, start: int) -> tuple[str, int]:
    """The content of the brace group opening at text[start] == '{' and the index just after it."""
    depth, i = 0, start
    while i < len(text):
        if text[i] == "{" and text[i - 1:i] != "\\":
            depth += 1
        elif text[i] == "}" and text[i - 1:i] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
        i += 1
    return text[start + 1:], len(text)


def title_from_main() -> str:
    main = re.sub(r"(?<!\\)%.*", "", (PAPER / "main.tex").read_text(encoding="utf-8"))
    m = re.search(r"\\title\s*(?:\[[^\]]*\])?\s*\{", main)
    if not m:
        sys.exit("[FAIL] no \\title{...} in main.tex")
    t = re.sub(r"\\(?:tnoteref|tnotemark|thanks|footnote)\s*(?:\[[^\]]*\])?\{[^{}]*\}", "", braced(main, m.end() - 1)[0])
    return re.sub(r"\s+", " ", t).strip()


def bib_entries(keys: list[str]) -> list[dict]:
    """The journal-fit citations from refs.bib: brace-balanced field values, so several fields on one
    line and braces inside a title ({F}lexible) both read correctly."""
    bib = (PAPER / "refs.bib").read_text(encoding="utf-8")
    field = re.compile(r"\s*([A-Za-z_]+)\s*=\s*")
    found = []
    for key in keys:
        m = re.search(r"@\w+\s*\{\s*" + re.escape(key) + r"\s*,", bib)
        if not m:
            sys.exit(f"[FAIL] citekey {key} not in refs.bib (journal-fit citations must be real)")
        f, i = {"key": key}, m.end()
        while (fm := field.match(bib, i)) and fm.end() < len(bib):
            i = fm.end()
            if bib[i] == "{":
                val, i = braced(bib, i)
            elif bib[i] == '"':
                j = bib.find('"', i + 1)
                val, i = bib[i + 1:j], j + 1
            else:
                vm = re.compile(r"[^,}\s]*").match(bib, i)
                val, i = vm.group(0), vm.end()
            f[fm.group(1).lower()] = re.sub(r"\s+", " ", re.sub(r"(?<!\\)[{}]", "", val)).strip()
            sep = re.compile(r"\s*,").match(bib, i)
            if not sep:
                break
            i = sep.end()
        lack = [k for k in ("author", "year", "title") if not f.get(k)]
        if lack:
            sys.exit(f"[FAIL] refs.bib entry {key} lacks {lack}: the journal-fit paragraph cites it by author and year")
        found.append(f)
    return found


def surname(author: str) -> str:
    author = author.strip()
    return author.split(",")[0].strip() if "," in author else author.split()[-1]


def harvard_inline(e: dict) -> str:
    people = [surname(a) for a in e["author"].split(" and ")]
    who = people[0] if len(people) == 1 else (f"{people[0]} and {people[1]}" if len(people) == 2 else f"{people[0]} et al.")
    return f"{who}, {e['year']}"


def harvard_ref(e: dict) -> str:
    names = []
    for a in e["author"].split(" and "):
        a = a.strip()
        if "," in a:
            sur, given = [x.strip() for x in a.split(",", 1)]
        else:
            parts = a.split(); sur, given = parts[-1], " ".join(parts[:-1])
        initials = "".join(g[0] + "." for g in given.replace("-", " ").split())
        names.append(f"{sur}, {initials}")
    where = " ".join(x for x in (e.get("journal") or e.get("booktitle", ""), e.get("volume", "")) if x)   # 保留 LaTeX 的 -- 连字符
    # an early-access article has no volume or pages: print its note and DOI instead
    extra = [] if (e.get("volume") or e.get("pages")) else [x for x in (e.get("note", ""), f"doi:{e['doi']}" if e.get("doi") else "") if x]
    tail = ", ".join(x for x in (where, e.get("pages", ""), *extra) if x).rstrip(".")
    return f"{', '.join(names)}, {e['year']}. {e['title'].rstrip('.')}." + (f" {tail}." if tail else "")


# ---------------------------------------------------------------- load
cfg = yaml.safe_load((PAPER / "submission.yaml").read_text(encoding="utf-8"))
title = title_from_main()
if cfg.get("title") and re.sub(r"\s+", " ", cfg["title"]).strip() != title:
    sys.exit(f"[FAIL] submission.yaml title differs from main.tex:\n  yaml: {cfg['title']}\n  main: {title}")
aff = cfg["affiliations"]
authors = cfg["authors"]
corr = [a for a in authors if a.get("corresponding")]
if not corr:
    sys.exit("[FAIL] no corresponding author flagged")
signatory = next((a for a in authors if a["name"] == cfg.get("signatory")), corr[0])
elsevier = cfg.get("venue_family", "elsevier") == "elsevier"
date = cfg.get("date") or dt.date.today().isoformat()


def aff_of(a: dict) -> dict:
    return aff[a["affiliations"][0]]


def place(f: dict, street: bool = True) -> str:
    """'<institution>, <address>, <city> <postcode>, <country>', skipping the parts an affiliation leaves empty."""
    city = " ".join(x for x in (esc(f.get("city", "")), esc(str(f.get("postcode", "") or ""))) if x)
    parts = [esc(f.get("institution", "")), esc(f.get("address", "")) if street else "", city, esc(f.get("country", ""))]
    return ", ".join(x for x in parts if x)


def missing(value, what: str) -> str:
    """An author fact, or a red marker on the title page when submission.yaml leaves it empty."""
    return esc(str(value)) if value else f"\\missing{{{what} missing}}"


# ---------------------------------------------------------------- title page
blocks = []
for a in authors:
    lines = []
    for tag in a["affiliations"]:
        f = aff[tag]
        lines.append((f"{esc(f['department'])},\\\\\n" if f.get("department") else "") + place(f) + ".\\\\")
    email = (f"\\href{{mailto:{a['email']}}}{{{esc(a['email'])}}}" if a.get("email") else missing("", "e-mail"))
    blocks.append(fill(
        "\\begin{minipage}{\\linewidth}\\centering\n{\\bfseries <<name>><<star>>\\par}\n<<aff_lines>>\n"
        "<<tel_line>>E-mail: <<email>>\\quad ORCID: <<orcid>>\\par\n\\end{minipage}\\par\\vspace{0.9em}\n",
        dict(name=esc(a["name"]), star="$^{*}$" if a.get("corresponding") else "", aff_lines="\n".join(lines),
             tel_line=f"Tel: {esc(a['tel'])}\\\\\n" if a.get("tel") else "",
             email=email, orcid=missing(a.get("orcid"), "ORCID"))))
bio_page = ("\\vspace{1.4em}\n" + "".join(f"{{\\bfseries {esc(a['name'])}}} {missing(a.get('bio'), 'biography')}\\par\n\\vspace{{0.6em}}\n"
                                         for a in authors)) if any(a.get("bio") for a in authors) else ""
funding = cfg.get("funding") or []
if cfg.get("funding_statement"):                      # the authors' own sentence is printed as given
    funding_sentence = esc(re.sub(r"\s+", " ", cfg["funding_statement"]).strip())
    for item in funding:                              # the list documents the grants: none may be missing from the sentence
        for code in re.findall(r"[A-Z0-9]*\d[A-Z0-9]{5,}", item):
            if code not in cfg["funding_statement"]:
                sys.exit(f"[FAIL] funding_statement lacks the grant {code} listed under funding")
else:
    funding_sentence = ("This work was supported by " + esc(", ".join(funding[:-1]) + (" and " if len(funding) > 1 else "") + funding[-1]) + ".") if funding else ""
ack = f"\\section*{{Acknowledgments}}\n{funding_sentence}\n" if funding_sentence else ""
title_tex = fill((TPL / "Title_Page.tpl.tex").read_text(encoding="utf-8"),
                 dict(title=esc(title), author_blocks="".join(blocks), bio_page=bio_page, acknowledgments=ack,
                      aux_guard=aux_guard("submission/Title_Page.tex")))

# ---------------------------------------------------------------- cover letter
cl = cfg["cover_letter"]
d = cfg.get("declarations", {})
decl = []
if d.get("originality", True):
    decl.append("We confirm that this work is original, has not been published elsewhere and is not under consideration by another journal.")
if d.get("all_authors_approved", True):
    decl.append(f"All authors have approved the manuscript and agree with its submission to \\journalname{{{esc(cfg['journal'])}}}.")
repo_url = (cfg.get("repository") or "").strip()


def with_repo(text: str) -> str:
    """A declaration sentence in which <<repository>> prints the repository address as a link."""
    if "<<repository>>" in text and not repo_url:
        sys.exit("[FAIL] a declaration names <<repository>> but submission.yaml has no repository")
    return f"\\url{{{repo_url}}}".join(esc(part) for part in text.split("<<repository>>"))


for k in ("competing_interests", "data_availability", "ai_use", "ethics"):
    if k == "ai_use" and d.get("ai_use_in_letter") is False:    # the disclosure belongs to the article; the letter need not repeat it
        continue
    text = (d.get("ai_use_letter") or d.get(k)) if k == "ai_use" else d.get(k)   # the letter may point to the full statement
    if text:
        decl.append(with_repo(text))
entries = bib_entries(cl.get("fit_citekeys", []))
if not entries:
    sys.exit("[FAIL] cover_letter.fit_citekeys is empty: name 3–5 recent papers from the target journal")
reviewers = ""
if cl.get("suggested_reviewers"):
    items = "".join(f"  \\item {esc(r['name'])}, {esc(r['affiliation'])}, {esc(r['email'])}. {esc(r.get('reason', ''))}\n" for r in cl["suggested_reviewers"])
    reviewers = "We suggest the following reviewers:\n\\begin{itemize}\n" + items + "\\end{itemize}\n\n"
if cl.get("excluded_reviewers"):
    items = "; ".join(f"{esc(r['name'])} ({esc(r.get('reason', ''))})" for r in cl["excluded_reviewers"])
    reviewers += f"We request that the following individuals not be invited to review: {items}.\n\n"
sf = aff_of(signatory)
sig = fill("<<name>>\\\\[0.2em]\n<<role_title>><<department>>, <<institution>>,\\\\\n<<address>>, <<city>> <<postcode>>, <<country>>.\\\\\n<<tel_line>>E-mail: \\href{mailto:<<email>>}{<<email>>}\n",
           dict(name=esc(signatory["name"]),
                role_title=(esc(signatory["role_title"]) + "\\\\\n") if signatory.get("role_title") else "",
                department=esc(sf["department"]), institution=esc(sf["institution"]), address=esc(sf["address"]),
                city=esc(sf["city"]), postcode=esc(str(sf["postcode"])), country=esc(sf["country"]),
                tel_line=f"Tel: {esc(signatory['tel'])}\\\\\n" if signatory.get("tel") else "",
                email=esc(signatory["email"])))
refs = "\\vspace{1.4em}\n{\\bfseries References}\\par\n\\small\n" + "".join(esc(harvard_ref(e)) + "\\par\n" for e in entries)
letter_tex = fill((TPL / "Cover_Letter.tpl.tex").read_text(encoding="utf-8"), dict(
    date=esc(date), editor=esc(cfg.get("editor", "Editor")), title=esc(title),
    article_type=esc(cfg.get("article_type", "research article")), journal=esc(cfg["journal"]),
    problem=esc(cl["problem"]), idea=esc(cl["idea"]),
    components=" ".join(esc(c) for c in cl["components"]), result=esc(cl["result"]),
    fit_topic=esc(cl["fit_topic"]), fit_citations="; ".join(harvard_inline(e) for e in entries),
    fit_gap=esc(cl["fit_gap"]), fit_close=esc(cl["fit_close"]), significance=esc(cl["significance"]),
    declarations=" ".join(decl), reviewers=reviewers, signatory_block=sig, references=refs,
    aux_guard=aux_guard("submission/Cover_Letter.tex")))

# ---------------------------------------------------------------- main.tex author block
fm = PAPER / "frontmatter-authors.tex"                 # main.tex: \input{frontmatter-authors}
anon = bool(cfg.get("anonymous"))
credit = " ".join(f"\\textbf{{{esc(a['name'])}}}: {esc(a['credit'])}." for a in authors if a.get("credit"))
switches = [                                          # \global: the file is read inside the frontmatter group
    "\\global\\anonymoustrue" if anon else "\\global\\anonymousfalse",
    f"\\gdef\\papercredit{{{credit}}}",
    f"\\gdef\\paperfunding{{{funding_sentence}}}",
    f"\\gdef\\paperrepo{{\\url{{{cfg.get('repository', '')}}}}}",
    f"\\gdef\\paperaiuse{{{esc(d.get('ai_use', '') or '')}}}",   # not an identity: printed in both branches
]
if anon:                                              # identities and funding stay out of the review sources
    # review_copy_prints_ai_use: false is the authors' decision to leave the statement out of the review copy
    aiuse = switches[4] if cfg.get("review_copy_prints_ai_use", True) else "\\gdef\\paperaiuse{}"
    blind = [switches[0], "\\gdef\\papercredit{}", "\\gdef\\paperfunding{}", "\\gdef\\paperrepo{}", aiuse,
             "\\author{}"]
    fm.write_text("% generated from submission.yaml by make_submission.py -- do not edit\n"
                  "% anonymous submission: author block intentionally empty (see submission/Title_Page.pdf)\n"
                  + "\n".join(blind) + "\n", encoding="utf-8")
elif elsevier:
    lines = list(switches)
    for a in authors:
        tag = a["affiliations"][0]
        lines.append(f"\\author[{tag}]{{{esc(a['name'])}}}" + ("\\cormark[1]" if a.get("corresponding") else "") + f"\\ead{{{esc(a['email'])}}}")
    for tag, f in aff.items():
        lines.append(f"\\affiliation[{tag}]{{organization={{{esc(f['department'])}, {esc(f['institution'])}}}, addressline={{{esc(f['address'])}}}, city={{{esc(f['city'])}}}, postcode={{{esc(str(f['postcode']))}}}, country={{{esc(f['country'])}}}}}")
    lines.append("\\cortext[1]{Corresponding author.}")
    if re.search(r"\\documentclass(?:\[[^\]]*\])?\{cas-", (PAPER / "main.tex").read_text(encoding="utf-8")):
        last = [esc(a["name"].split()[-1]) for a in authors]     # Elsevier CAS prints the authors in the running footer
        lines.append("\\shortauthors{" + (last[0] if len(last) == 1 else " and ".join(last) if len(last) == 2 else last[0] + " et~al.") + "}")
else:                                                 # IEEEtran: one \author with the affiliations in \thanks
    names = [esc(a["name"]).replace(" ", "~") for a in authors]
    byline = names[0] if len(names) == 1 else (" and ".join(names) if len(names) == 2 else ", ".join(names[:-1]) + ", and " + names[-1])
    thanks = []
    for a in authors:
        where = [(f"the {esc(aff[t]['department'])}, " if aff[t].get("department") else "the ") + place(aff[t], street=False)
                 for t in a["affiliations"]]
        mail = f" (e-mail: {esc(a['email'])})" if a.get("email") else ""
        thanks.append(f"\\thanks{{{esc(a['name'])} is with {where[0]}" + "".join(f", and also with {w}" for w in where[1:]) + f"{mail}.}}")
    thanks.append("\\thanks{Corresponding author: " + " and ".join(esc(a["name"]) for a in corr) + ".}")
    lines = list(switches) + ["\\author{" + byline + "%\n" + "%\n".join(thanks) + "}"]
if not anon:
    fm.write_text("% generated from submission.yaml by make_submission.py -- do not edit\n" + "\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- availability sentence of both documents
# macros/availability.tex defines \paperavailability. A double-anonymous review copy withholds the address unless
# review_copy_prints_repository is set: the address then identifies the authors, and that is their decision.
avail = (d.get("data_availability") or "").strip()
sentence = ""                                         # no statement: the macro prints nothing, the documents still compile
if avail:
    shown = (not anon) or bool(cfg.get("review_copy_prints_repository")) or "<<repository>>" not in avail
    sentence = with_repo(avail) if shown else esc(
        d.get("data_availability_anonymous")
        or "The data and code are publicly available, and the address is withheld for anonymous review.")
(PAPER / "macros").mkdir(exist_ok=True)
(PAPER / "macros" / "availability.tex").write_text(
    "% generated from submission.yaml by make_submission.py -- do not edit\n"
    f"\\newcommand{{\\paperavailability}}{{{sentence}}}\n", encoding="utf-8")

# ---------------------------------------------------------------- write, compile, clean
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "Title_Page.tex").write_text(title_tex, encoding="utf-8")
(OUT / "Cover_Letter.tex").write_text(letter_tex, encoding="utf-8")
print(f"[OK] rendered {OUT / 'Title_Page.tex'} and {OUT / 'Cover_Letter.tex'}; authors -> {fm}")
if not args.no_pdf:
    for stem in ("Title_Page", "Cover_Letter"):
        for _ in range(2):
            # the templates load inputenc, fontenc and mathptmx: a pdfLaTeX document (Overleaf's default engine)
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"], cwd=OUT, capture_output=True, text=True)
        log = (OUT / f"{stem}.log").read_text(errors="replace")
        if r.returncode != 0 or "\n!" in log:
            sys.exit(f"[FAIL] {stem}.tex did not compile; see {OUT / (stem + '.log')}")
        pages = re.search(r"Output written on .*?\((\d+) page", log)
        print(f"[OK] {stem}.pdf ({pages.group(1) if pages else '?'} pages)")
    for junk in OUT.glob("*"):
        if junk.suffix not in {".tex", ".pdf"}:
            junk.unlink()
    print(f"[OK] submission/ holds exactly: {sorted(p.name for p in OUT.iterdir())}")
