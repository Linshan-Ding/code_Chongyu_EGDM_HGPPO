#!/usr/bin/env python3
"""Derived statistics for the manuscript, recomputed from the archived per-case results.

This script is bound to the code and data of the first study (v1): run it on commit 1dde96e (archive/v1/README.md).

Run from the code repository root:

    python paper_assets/formal-v4/scripts/derive.py

Inputs (read only): outputs/formal-v4/formal/{blind,transfer}/per-case.csv, search-curves.csv.
Outputs: paper_assets/formal-v4/derived/*.csv. The tests are the study's own code (agent/formal/statistics.py):
two-level stratified bootstrap intervals and configuration-level sign-permutation tests with Holm's
correction. Published result files are not modified.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from agent.formal.statistics import all_pairs, stats  # noqa: E402
from reproducibility.formal_v4_paper import PANELS, PAPER_METHOD, _case_records  # noqa: E402

FORMAL = REPO / "outputs" / "formal-v4" / "formal"
OUT = REPO / "paper_assets" / "formal-v4" / "derived"
REGISTERED = "always"


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / name} ({len(rows)} rows)")


def factors(cell: str) -> dict:
    size, scenario, load, reloc = cell.split("-")
    return dict(size=size, scenario=scenario, load=f"0.{load}", relocation=f"{int(reloc) / 100:.1f}")


def main() -> None:
    blind = _case_records(FORMAL / "blind", PANELS["blind"])
    transfer = _case_records(FORMAL / "transfer", PANELS["transfer"])

    # Transfer panel: one post hoc family over all 55 unordered pairs, the same analysis as blind-pairwise.csv.
    write("transfer-pairs.csv", all_pairs(transfer, PAPER_METHOD))

    # Registered analysis: the registered primary against the ten other methods, Holm over ten.
    write("blind-registered.csv", stats(blind, primary=REGISTERED))
    write("transfer-registered.csv", stats(transfer, primary=REGISTERED))

    # Per size, the paper method against the ten other methods (Holm over ten within the size).
    rows = []
    for split, records in (("blind", blind), ("transfer", transfer)):
        for size in PANELS[split]:
            part = [r for r in records if r["size"] == size]
            for r in stats(part, primary=PAPER_METHOD):
                rows.append(dict(panel=split, size=size, **r))
    write("by-size-pce.csv", rows)

    # Factor-level means on the blind panel (case-equal means).
    acc = defaultdict(list)
    for r in blind:
        for factor, level in factors(r["cell"]).items():
            acc[r["method"], factor, level].append(r["mean_tardiness"])
    write("factor-means.csv", [dict(method=m, factor=f, level=l, cases=len(v), mean_tardiness=mean(v))
                               for (m, f, l), v in sorted(acc.items())])

    # Per-case paired differences of the paper method against every other method (negative favours PCE).
    by = {(r["method"], r["case"]): r for r in blind}
    cases = sorted({r["case"] for r in blind})
    methods = sorted({r["method"] for r in blind} - {PAPER_METHOD})
    diff_rows = []
    for c in cases:
        ref = by[PAPER_METHOD, c]
        for m in methods:
            diff_rows.append(dict(case=c, **factors(ref["cell"]), method=m,
                                  pce_minus_method=ref["mean_tardiness"] - by[m, c]["mean_tardiness"],
                                  relative=(ref["mean_tardiness"] - by[m, c]["mean_tardiness"]) / by[m, c]["mean_tardiness"]
                                  if by[m, c]["mean_tardiness"] > 0 else 0.0))
    write("paired-differences.csv", diff_rows)

    # Decision times: per-case 95th percentile of the decision latency and the total decision time per case.
    rows = []
    for split, records in (("blind", blind), ("transfer", transfer)):
        group = defaultdict(list)
        for r in records:
            group[r["method"], r["size"]].append(r)
            group[r["method"], "all"].append(r)
        for (m, s), v in sorted(group.items()):
            rows.append(dict(panel=split, method=m, size=s, cases=len(v),
                             max_case_p95_ms=max(x["p95_ms"] for x in v),
                             mean_case_p95_ms=mean(x["p95_ms"] for x in v),
                             mean_decision_s_per_case=mean(x["decision_ms"] for x in v) / 1000.0))
    write("decision-times.csv", rows)

    # Search curves: incumbent tardiness on the 36 diagnostic cases after every round, per seed and summarized.
    with (FORMAL / "search-curves.csv").open(encoding="utf-8-sig", newline="") as f:
        curve = list(csv.DictReader(f))
    group = defaultdict(list)
    for r in curve:
        group[r["method"], int(r["generation"])].append((float(r["diagnostic_tardiness"]), int(r["charged_episodes"])))
    write("search-curve-summary.csv", [
        dict(method=m, generation=g, seeds=len(v), mean_diagnostic=mean(x[0] for x in v),
             min_diagnostic=min(x[0] for x in v), max_diagnostic=max(x[0] for x in v),
             mean_charged_episodes=mean(x[1] for x in v))
        for (m, g), v in sorted(group.items())])


if __name__ == "__main__":
    main()
