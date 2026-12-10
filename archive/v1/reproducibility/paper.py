"""Rebuild the current paper from the released case scores and frozen programs."""

import argparse
import json
from math import isclose
from pathlib import Path

from agent.formal.evidence import file_hash
from agent.formal.pce_assessment import check_freeze, read_csv
from agent.formal.pce_report import deployment_ranking, seed_tables
from agent.formal.protocol import (
    EPS,
    PCE_ARMS,
    PCE_CONTRASTS,
    PCE_STUDY,
    REGISTERED_PRIMARY,
    immutable,
)
from agent.formal.selection import choose
from agent.formal.statistics import paired_seed_contrasts
from agent.formal.tables import csv_file
from agent.paper.storage import json_digest, read_json, write_json

# The signed formal-v4 command imports these three historical entry points by name.
from .formal_v4_paper import PAPER_METHOD as ORIGINAL_PAPER_METHOD
from .formal_v4_paper import TABLE_INPUTS, build_tables, mechanism
from .pce_inputs import SPLITS, registration
from .release import PROJECT, isolated

__all__ = [
    "PAPER_METHOD",
    "TABLE_INPUTS",
    "build_tables",
    "main",
    "mechanism",
    "rebuild",
    "replay_case",
]

# This is a manuscript decision after the supplemental results were available.
# The primary recorded by each experiment is read separately from its protocol.
PAPER_METHOD = "pce-incumbent-only"
SOURCE = PROJECT / "outputs" / PCE_STUDY
EVIDENCE = PROJECT / "reproducibility" / PCE_STUDY
OUTPUT = PROJECT / "outputs/manuscript"


def verified_deployment(frozen, reg):
    """Repeat selection on the recorded independent scores, without consulting either test panel."""
    if (
        frozen["selection"] != json_digest(reg["panels"]["selection"])
        or frozen["primary"] != reg["primary"]
    ):
        raise ValueError("The supplemental freeze and its registration disagree")
    scores, catalog = frozen["scores"], frozen["catalog"]
    for method in reg["methods"]:
        options = {}
        for seed in reg["seeds"]:
            run = f"{method}/{seed}"
            pool = {key: catalog[key] for key in frozen["eligible"][run]}
            if choose(pool, scores) != frozen["runs"][run]:
                raise ValueError(f"Seed-level freeze differs: {run}")
            options.update(pool)
        if choose(options, scores) != frozen["methods"][method]:
            raise ValueError(f"Deployment freeze differs: {method}")
    solver = frozen["methods"][PAPER_METHOD]
    return {
        "format": "formal-tardiness-deployment-1",
        "method": PAPER_METHOD,
        "solver": solver,
        "descriptor": catalog[solver],
    }


def _label(split, rows):
    return [
        dict(panel=split, paper_primary=r["method"] == PAPER_METHOD, **r) for r in rows
    ]


def verified_inputs():
    manifest = read_json(EVIDENCE / "published-sha256.json")
    for name, digest in manifest["server_files"].items():
        if file_hash(SOURCE / name) != digest:
            raise ValueError(f"Supplemental release checksum mismatch: {name}")
    reg = registration()
    frozen = check_freeze(SOURCE, reg)
    summary = read_json(SOURCE / "summary.json")
    if summary["freeze"] != json_digest(frozen):
        raise ValueError("Published scores refer to a different supplemental freeze")
    return reg, frozen, summary, manifest


def rebuild(output=OUTPUT, *, tables_only=False):
    output = isolated(output, manuscript=True)
    reg, frozen, summary, manifest = verified_inputs()
    deployment = verified_deployment(frozen, reg)
    tables = {
        name: []
        for name in (
            "seed-summary",
            "by-seed",
            "deployment-ranking",
            "deployment-by-size",
            "paired-contrasts",
        )
    }
    counts = {}
    for split in SPLITS:
        cases = reg["panels"][split]
        rows = read_csv(SOURCE / split / "seed-cases.csv")
        for row in rows:
            if frozen["runs"][f"{row['method']}/{row['design_seed']}"] != row["solver"]:
                raise ValueError(
                    f"Seed score belongs to another frozen solver: {row['case']}"
                )
        means, per_seed, _ = seed_tables(rows, reg, split)
        for row in means:
            row["rank"] = 1 + sum(
                m["mean_tardiness"] < row["mean_tardiness"] for m in means
            )
        tables["seed-summary"].extend(_label(split, means))
        tables["by-seed"].extend(_label(split, per_seed))
        deployed = read_csv(SOURCE / split / "deployment-cases.csv")
        ranking = deployment_ranking(deployed, cases)
        if ranking != summary["panels"][split]["deployment_ranking"]:
            raise ValueError(
                f"Deployment ranking differs from the published {split} results"
            )
        tables["deployment-ranking"].extend(_label(split, ranking))
        for size in dict.fromkeys(c["size"] for c in cases):
            part = deployment_ranking(
                [r for r in deployed if r["size"] == size],
                [c for c in cases if c["size"] == size],
            )
            tables["deployment-by-size"].extend(
                dict(size=size, **r) for r in _label(split, part)
            )
        counts[split] = {
            "cases": len(cases),
            "seed_rows": len(rows),
            "deployment_rows": len(deployed),
        }
        if split == "blind":
            contrasts, _ = paired_seed_contrasts(
                rows, PCE_ARMS, reg["seeds"], PCE_CONTRASTS
            )
            if contrasts != summary["contrasts"]:
                raise ValueError(
                    "Recomputed paired contrasts differ from the registered analysis"
                )
            tables["paired-contrasts"] = contrasts

    identity = {
        "paper_primary": PAPER_METHOD,
        "selection": "post_hoc_after_supplemental_results",
        "study": PCE_STUDY,
        "analysis": reg["analysis"],
        "formal_v4_registered_primary": REGISTERED_PRIMARY,
        "formal_v4_retrospective_paper_method": ORIGINAL_PAPER_METHOD,
        "supplemental_registered_primary": reg["primary"],
        "registered_contrasts": reg["contrasts"],
        "design_seeds": reg["seeds"],
        "selection_cases": len(reg["panels"]["selection"]),
        "panels": counts,
        "solver": deployment["solver"],
        "freeze_digest": summary["freeze"],
    }
    if not tables_only:
        from .manuscript_mechanism import trace_guards

        records = manifest["run_records"]
        archive = EVIDENCE / records["file"]
        if file_hash(archive) != records["sha256"]:
            raise ValueError("Supplemental round archive checksum mismatch")
        guards, mechanism = trace_guards(
            archive, PAPER_METHOD, reg, frozen, summary["design_replay"]
        )
        tables["conditional-candidates"] = guards
        write_json(output / "mechanism.json", mechanism)
    for name, data in tables.items():
        csv_file(output / f"{name}.csv", data)
    write_json(output / "deployment.json", deployment)
    write_json(output / "paper-method.json", identity)
    return output


def replay_case(case_id, work):
    from agent.formal.simulation import materialize, measure, replay

    work = isolated(work, manuscript=True)
    if work.is_relative_to(OUTPUT) or OUTPUT.is_relative_to(work):
        raise ValueError("Use a work directory outside the manuscript tables")
    reg, frozen, _, _ = verified_inputs()
    cases = {
        c["instance_id"]: (split, c) for split in SPLITS for c in reg["panels"][split]
    }
    if case_id not in cases:
        raise ValueError(f"Unknown blind or transfer case ID: {case_id}")
    split, case = cases[case_id]
    deployment = verified_deployment(frozen, reg)
    desc, solver = deployment["descriptor"], deployment["solver"]
    immutable(work / "registry.json", reg)
    immutable(work / "freeze.json", frozen)
    materialize(work, [case])
    row = measure(work, None, [desc], [case])[solver][0]
    replay((work, case, desc))
    reference = next(
        r
        for r in read_csv(SOURCE / split / "deployment-cases.csv")
        if r["method"] == PAPER_METHOD and r["case"] == case_id
    )
    expected = float(reference["mean_tardiness"])
    if not isclose(row["z"], expected, abs_tol=EPS, rel_tol=0):
        raise ValueError(
            f"Single-case tardiness differs from the published score: {case_id}"
        )
    return {
        "method": PAPER_METHOD,
        "solver": solver,
        "case": case_id,
        "mean_tardiness": row["z"],
        "published_mean_tardiness": expected,
        "trace": row["trace"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--tables-only",
        action="store_true",
        help="Skip the round-by-round mechanism audit",
    )
    modes.add_argument(
        "--replay-case",
        metavar="ID",
        help="Run the frozen manuscript program and verify one published case",
    )
    parser.add_argument(
        "--work-dir", type=Path, help="Working directory for --replay-case"
    )
    parser.add_argument(
        "--output", type=Path, help="Destination for the current manuscript results"
    )
    args = parser.parse_args(argv)
    if args.replay_case:
        if args.output:
            parser.error("--output applies to tables; use --work-dir for case replay")
        work = args.work_dir or PROJECT / "result/reproduction/manuscript-case"
        print(json.dumps(replay_case(args.replay_case, work), indent=2))
    else:
        if args.work_dir:
            parser.error("--work-dir requires --replay-case")
        print(rebuild(args.output or OUTPUT, tables_only=args.tables_only), flush=True)
