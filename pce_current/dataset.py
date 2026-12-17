"""Portable, offline access to all final programs and case-level measurements."""

import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

from pce2.engine import require, run
from pce2.panels import CONTROLS, REPS
from pce2.panels import panels as current_specs
from pce_current.policy import DEPLOYMENT, METHOD, validate
from pce_current.results import comparisons, group_results, panels, pilot_gate
from pce_rework.panels import OPPONENTS, case_sets
from rhca import search
from rhca.config import ROOT, raw
from rhca.dsl.canonical import program_id
from rhca.episode import simulate
from rhca.study import evaluation, protocol
from rhca.util import file_hash, json_digest, read_json

PUBLIC = ROOT / "results"
DATA = "study.json.gz"
OLD = ("confirmatory", "generalisation", "tiny")
R1_METHOD = "pce-revised"


def specs():
    """Use the registered case generators, including the two distinct namespaces."""
    protocol.require_lock()
    return {p: current_specs(p, "r2") for p in REPS} | case_sets("formal", "r1")


def content(data):
    """Quantize numerical summaries only for cross-platform identity checks."""
    if isinstance(data, dict):
        return {k: content(v) for k, v in data.items()}
    if isinstance(data, list):
        return [content(v) for v in data]
    return round(data, 10) if isinstance(data, float) else data


def catalog(data):
    return {
        name: {
            "cases": len(panel["cases"]),
            "runs": len(panel["runs"]),
            "observations": len(panel["cases"]) * len(panel["runs"]),
            "methods": dict(Counter(r["method"] for r in panel["runs"])),
        }
        for name, panel in data["panels"].items()
    }


def verify(data):
    """Check solver hashes, complete design indices, cohorts and every score vector."""
    cases = specs()
    require(
        data["schema"] == 1 and data["protocol"] == protocol.source_hash(),
        "Wrong protocol",
    )
    require(data["panels"].keys() == cases.keys(), "Incomplete panels")
    methods = catalog(data)
    for key, desc in data["programs"].items():
        require(json_digest(desc) == key, "Program changed")
        if "r2" in desc:
            validate(desc["r2"])
    for phase, n in REPS.items():
        require(
            methods[phase]["methods"] == CONTROLS | {METHOD: n},
            "Current cohort changed",
        )
    require(
        methods["holdout"]["methods"]
        == {m: 10 for m in (*OPPONENTS, R1_METHOD, "matched-single")},
        "R1 comparison changed",
    )
    settings = raw("study.yaml")
    repeats = settings["stages"]["confirmatory"]["runs"]
    designs = {
        m: repeats[search.method(m, settings)["role"]] for m in search.methods(settings)
    }
    require(
        Counter(r["method"] for r in data["designs"]) == designs
        and Counter(r["method"] for r in data["r1_designs"]) == {R1_METHOD: 10},
        "Missing original designs",
    )
    historical = dict(designs) | {
        R1_METHOD: 10,
        METHOD: 10,
        "Fixed-ATC": 1,
        "Periodic-ATC": 1,
        "Urgent-ATC": 1,
        "RH-ALNS": 3,
        evaluation.START: 1,
    }
    require(
        all(methods[p]["methods"] == historical for p in OLD),
        "Historical cohort changed",
    )
    identities = {}
    for name, block in data["panels"].items():
        expected = cases[name]
        require(
            json_digest(expected) == block["panel_sha256"]
            and [evaluation.case_info(s) for s in expected] == block["cases"],
            "Different case generation",
        )
        seen = Counter()
        for row in block["runs"]:
            m, i, key = row["method"], row["index"], row["solver"]
            require(
                i == seen[m] and key in data["programs"],
                "Invalid design index or solver",
            )
            seen[m] += 1
            identity = (m, i, "pilot" if name == "pilot" and m == METHOD else "formal")
            fingerprint = (key, row["seed"])
            require(
                identities.setdefault(identity, fingerprint) == fingerprint,
                "Changed design",
            )
            values = block["solvers"][key]
            require(not values.get("failed"), "Failed solver")
            for field in evaluation.FIELDS:
                series = values[field]
                require(
                    len(series) == len(expected)
                    and all(math.isfinite(x) and x >= 0 for x in series),
                    "Incomplete or invalid measurements",
                )
            if m == METHOD:
                validate(data["programs"][key]["r2"])
                require(len(values["trace"]) == len(expected), "Missing action hashes")
                for field in ("replacements", "deferred"):
                    require(
                        values[field] == [0] * len(expected), "Disallowed main action"
                    )
        require(
            set(block["solvers"]) == {r["solver"] for r in block["runs"]},
            "Unreferenced scores",
        )
    checked = set()
    for record in data["designs"] + data["r1_designs"]:
        design = (record["method"], record["index"], "formal")
        keys = record["checkpoints"]
        require(
            design not in checked
            and identities[design] == (keys[record["program_id"]], record["seed"])
            and all(
                program_id(data["programs"][key]["program"]) == pid
                for pid, key in keys.items()
            )
            and all(step["program"] in keys for step in record["trajectory"]),
            "Checkpoint or design mismatch",
        )
        checked.add(design)
    if "checkpoint_scores" in data:
        verify_checkpoints(data)
    deployed = read_json(DEPLOYMENT)
    require(
        deployed["method"] == METHOD
        and deployed["solver"] == identities[METHOD, deployed["index"], "formal"][0]
        and deployed["policy"] == data["programs"][deployed["solver"]],
        "Deployment mismatch",
    )


def verify_checkpoints(data):
    """Match the released search curves to the case scores of each distinct checkpoint."""
    scores = data["checkpoint_scores"]
    block = data["panels"]["confirmatory"]
    required = set()
    for record in data["designs"]:
        for step in record["trajectory"]:
            key = record["checkpoints"][step["program"]]
            required.add(key)
            row = scores.get(key, [])
            require(
                len(row) == len(block["cases"])
                and all(math.isfinite(z) and z >= 0 for z in row)
                and fmean(row) == step["test_mean_tardiness"]
                and (key not in block["solvers"] or row == block["solvers"][key]["z"]),
                "Invalid checkpoint scores",
            )
    require(set(scores) == required, "Unexpected checkpoint")


def grouped(panel, include=None):
    groups = {}
    for row in panel["runs"]:
        if include is None or row["method"] in include:
            groups.setdefault(row["method"], []).append(panel["solvers"][row["solver"]])
    return groups


def statistics(data):
    """Recompute the active ranking and all 12 exploratory contrasts from raw scores."""
    results = {}
    for phase in REPS:
        block = data["panels"][phase]
        groups = grouped(block)
        results[phase] = panels(groups, block["cases"])
        if phase == "formal":
            results["comparisons"] = comparisons(groups, block["cases"])
    cohort = {row["method"] for row in data["designs"]} | {R1_METHOD, METHOD}
    for name in OLD:
        block = data["panels"][name]
        groups = grouped(block, cohort)
        results["formal"]["old-" + name] = group_results(
            groups, list(range(len(block["cases"])))
        )
    results["gate"] = pilot_gate(results["pilot"])
    return results


def load(root=PUBLIC):
    manifest = read_json(root / "manifest.json")
    require(
        file_hash(root / DATA) == manifest["sha256"], "Study archive checksum mismatch"
    )
    with gzip.open(root / DATA, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    verify(data)
    require(catalog(data) == manifest["panels"], "Manifest cohort mismatch")
    return data


def verified_statistics(data, root=PUBLIC):
    result = statistics(data)
    manifest = read_json(root / "manifest.json")
    require(
        json_digest(content(result)) == manifest["statistics_sha256"], "Results differ"
    )
    return result


def replay(data, panel, method, index, case_index):
    """Re-run one designated frozen program. Wall-clock measurements are not deterministic."""
    block = data["panels"][panel]
    require(0 <= case_index < len(block["cases"]), "Case index out of range")
    entry = next(
        (r for r in block["runs"] if r["method"] == method and r["index"] == index),
        None,
    )
    require(entry is not None, "Unknown method or design index for this panel")
    key = entry["solver"]
    desc = data["programs"][key]
    spec = specs()[panel][case_index]
    expected = block["solvers"][key]
    if method == METHOD:
        validate(desc["r2"])
        row = run(spec, desc["r2"])["row"]
        require(
            row["trace"] == expected["trace"][case_index]
            and not row["deferred"]
            and not row["replacements"],
            "Different main trace",
        )
    else:
        row = simulate(spec, desc)[0]
    require(
        all(row[k] == expected[k][case_index] for k in ("z", "events", "tardy")),
        "Episode differs from recorded result",
    )
    return {
        "case": spec["instance_id"],
        "method": method,
        "index": index,
        "z": row["z"],
        "events": row["events"],
    }


def export_csv(data, path):
    """Write one row per design and case, including rules and the R1 holdout."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    fields = (
        "z",
        "tardy",
        "events",
        "p95_ms",
        "decision_ms",
        "moves",
        "pressure_events",
        "replacements",
        "deferred",
        "trace",
    )
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "panel",
                "method",
                "index",
                "seed",
                "solver",
                "case_index",
                "instance_id",
                "orders",
                *fields,
            ]
        )
        for name, block in data["panels"].items():
            for r in block["runs"]:
                values = block["solvers"][r["solver"]]
                for i, case in enumerate(block["cases"]):
                    writer.writerow(
                        [
                            name,
                            r["method"],
                            r["index"],
                            r["seed"],
                            r["solver"],
                            i,
                            case["instance_id"],
                            case["orders"],
                            *(values[k][i] if k in values else "" for k in fields),
                        ]
                    )
