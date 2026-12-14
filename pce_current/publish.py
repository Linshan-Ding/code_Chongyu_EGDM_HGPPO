"""Prepare the public study from the locally verified archives, using an allowlist."""

import gzip
import json
from collections import Counter

from pce2.engine import require
from pce2.panels import R1, REPS, SOURCE
from pce_current.dataset import (
    DATA,
    OLD,
    PUBLIC,
    catalog,
    content,
    specs,
    statistics,
    verify,
)
from pce_current.policy import METHOD
from pce_current.supplement import MEASUREMENTS
from rhca.config import ROOT
from rhca.dsl.canonical import program_id
from rhca.study import evaluation, protocol
from rhca.util import file_hash, json_digest, read_json

ORIGINAL = ROOT / "runs" / SOURCE / "collected/runs/confirmatory"
REVISION = ROOT / "runs" / R1


def design_info(record, index, programs):
    """Retain the selected DSL programs, trajectory and budgets, never service payloads."""
    require(
        record["status"] == "complete"
        and program_id(record["program"]) == record["program_id"],
        "Invalid design",
    )
    keys = {}
    for pid, program in record["programs"].items():
        require(program_id(program) == pid, "Invalid checkpoint")
        desc = {"program": program}
        key = json_digest(desc)
        programs[key] = desc
        keys[pid] = key
    fields = (
        "method",
        "seed",
        "program_id",
        "complexity",
        "calls",
        "tokens",
        "truncated_calls",
        "ledger",
        "budget",
        "trajectory",
        "validation_mean_tardiness",
    )
    return {
        "index": index,
        "checkpoints": keys,
        **{k: record[k] for k in fields if k in record},
    }


def add_table(block, table, programs):
    require(
        table["panel_sha256"] == block["panel_sha256"]
        and table["cases"] == block["cases"],
        "Mismatched panel",
    )
    for entry in table["runs"]:
        key = entry["solver"]
        require(
            program_id(programs[key]["program"]) == entry["program_id"],
            "Unknown program",
        )
        block["runs"].append(entry)
        values = table["solvers"][key]
        require(
            block["solvers"].setdefault(key, values) == values,
            "Conflicting measurements",
        )


def build(summary, selected, profiles, references, source):
    cases = specs()
    programs = {}
    blocks = {
        name: {
            "panel_sha256": json_digest(rows),
            "cases": [evaluation.case_info(s) for s in rows],
            "runs": [],
            "solvers": {},
        }
        for name, rows in cases.items()
    }
    original = read_json(ORIGINAL / "evaluation/confirmatory.json")
    curves = {
        (row["method"], row["index"]): row["steps"]
        for row in read_json(ORIGINAL / "evaluation/confirmatory-trajectories.json")[
            "runs"
        ]
    }
    designs = []
    for r in original["runs"]:
        directory = ORIGINAL / "design" / r["method"] / f"run-{r['index']:02d}"
        record = read_json(directory / "result.json")
        design = design_info(record, r["index"], programs)
        curve = curves.pop((r["method"], r["index"]))
        require(
            [
                {k: v for k, v in step.items() if k != "test_mean_tardiness"}
                for step in curve
            ]
            == design["trajectory"],
            "Different convergence history",
        )
        design["trajectory"] = curve
        designs.append(design)
    require(not curves, "Unused convergence history")
    revision = []
    for i in range(10):
        record = read_json(REVISION / "formal" / f"run-{i:02d}/result.json")
        revision.append(design_info(record, i, programs))
    for name in OLD:
        table = read_json(ORIGINAL / f"evaluation/{name}.json")
        block = blocks[name]
        add_table(block, table, programs)
        indices = Counter()
        for rule in table["rules"] + table["references"]:
            key = rule["solver"]
            if "name" in rule:
                method = rule["name"]
                desc = evaluation.references()[method]
            else:
                method = rule["rule"]
                desc = {k: rule[k] for k in ("rule", "parameters", "seed")}
            require(json_digest(desc) == key, "Changed rule identity")
            programs[key] = desc
            block["runs"].append(
                {
                    "method": method,
                    "index": indices[method],
                    "seed": rule.get("seed"),
                    "solver": key,
                }
            )
            indices[method] += 1
            block["solvers"][key] = table["solvers"][key]
    verified = read_json(REVISION / "formal-verified.json")
    for name in ("holdout", *OLD):
        dirs = [REVISION / "formal" / f"run-{i:02d}" for i in range(10)]
        if name == "holdout":
            dirs.insert(0, REVISION / "reference-scores")
        for root, digest in zip(dirs, verified[name], strict=True):
            table = read_json(root / f"{name}.json")
            require(json_digest(table) == digest, "Different R1 assessment")
            add_table(blocks[name], table, programs)
    for r in read_json(source / "refs.json")["rows"]:
        key = json_digest({"program": r["program"]})
        require(key in programs, "Missing current baseline")
        for phase in REPS:
            group = blocks[phase]
            group["runs"].append(
                {k: r[k] for k in ("method", "index", "seed", "program_id")}
                | {"solver": key}
            )
            group["solvers"][key] = references[phase][r["method"]][r["index"]]
    for name, rows in selected.items():
        phase = "pilot" if name == "pilot" else "formal"
        for i, (r, profile) in enumerate(zip(rows, profiles[phase], strict=True)):
            key = r["solver"]
            require(json_digest(profile["policy"]) == key, "Changed main solver")
            programs[key] = profile["policy"]
            blocks[name]["runs"].append(
                {
                    "method": METHOD,
                    "index": i,
                    "solver": key,
                    "seed": profile["seed"],
                    "source": r["source"],
                }
            )
            blocks[name]["solvers"][key] = {k: r[k] for k in MEASUREMENTS}
    analysis = read_json(ORIGINAL / "analysis/analysis.json")
    return {
        "schema": 1,
        "protocol": protocol.source_hash(),
        "programs": programs,
        "panels": blocks,
        "designs": designs,
        "r1_designs": revision,
        "original_analysis": {
            k: analysis[k] for k in ("usage", "tokens_by_role", "mechanism")
        },
        "design_usage": {
            phase: [
                read_json(source / phase / f"run-{i:02d}/result.json")["usage"]
                for i in range(n)
            ]
            for phase, n in REPS.items()
        },
        "sources": summary["sources"],
    }


def publish(summary, selected, profiles, references, source, output=PUBLIC):
    data = build(summary, selected, profiles, references, source)
    verify(data)
    result = statistics(data)
    require(
        all(summary[key] == value for key, value in result.items()),
        "Independent calculation differs from sealed results",
    )
    output.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    (output / DATA).write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    manifest = {
        "schema": 1,
        "method": METHOD,
        "scope": "retrospective",
        "source": summary["source"],
        "model": "deepseek-flash",
        "reasoning_effort": "high",
        "sha256": file_hash(output / DATA),
        "protocol": data["protocol"],
        "panels": catalog(data),
        "statistics_sha256": json_digest(content(result)),
        "archives": {
            SOURCE: read_json(ORIGINAL.parents[2] / "COMPLETE.json")["archive_sha256"],
            R1: read_json(REVISION / "COMPLETE.json")["archive_sha256"],
        },
        "evidence": summary["evidence"],
    }
    (output / "manifest.json").write_bytes(
        (json.dumps(manifest, indent=2) + "\n").encode()
    )
