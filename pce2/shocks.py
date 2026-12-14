"""Exploratory D4 breakdown by arrival cohort, from accepted witnesses only."""

import argparse
import gzip
import json
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from pce2.analysis import write_csv
from pce2.archive import ARCHIVE
from pce2.engine import require
from pce2.panels import CONTROLS, METHOD, REPS, SHARDS, mask
from pce2.study import OFF, STATIC, collect
from rhca.config import project
from rhca.episode import mean_tardiness, witness_path
from rhca.util import file_hash, read_json


def segments(orders, breaks):
    """Use the generator's zero-based index j/(N-1), not elapsed clock time."""
    parts = [[], [], []]
    n = len(orders)
    require(
        n >= 3 and sorted(o[0] for o in orders) == list(range(n)), "Invalid order IDs"
    )
    for row in orders:
        pos = row[0] / (n - 1)
        parts[int(pos >= breaks[0]) + int(pos >= breaks[1])].append(row)
    return [mean_tardiness(rows) for rows in parts]


def breakdown(home):
    proof = read_json(home / "COMPLETE-AUDIT.json")
    require(
        proof["verified"] and proof["archive_sha256"] == file_hash(home / ARCHIVE),
        "Archive not accepted",
    )
    data, audit = collect(home, "formal")
    groups = data["formal"]
    cases = audit["cases"]
    columns = mask(cases, "d4")
    cfg = project().instance.implementation_choices
    lookups = {key: [None] * count for key, count in CONTROLS.items()}
    for shard in range(SHARDS):
        table = read_json(home / "controls/formal" / f"{shard}.json")
        for row in table["runs"]:
            lookups[row["method"]][row["index"]] = row["solver"]
    for method in (METHOD, OFF, STATIC):
        lookups[method] = [row["solver"] for row in groups[method]]
    expected = defaultdict(list)
    for method, solvers in lookups.items():
        root = Path(
            "formal-references"
            if method in CONTROLS
            else "formal-sim/formal/assessment"
        )
        for index, key in enumerate(solvers):
            for col in columns:
                path = witness_path(root, key, cases[col]["instance_id"]).as_posix()
                expected[path].append((method, index, col))
    metrics = defaultdict(list)
    with tarfile.open(home / ARCHIVE, "r:") as package:
        for entry in package:
            if entry.name not in expected:
                continue
            record = json.loads(gzip.decompress(package.extractfile(entry).read()))
            values = segments(record["orders"], cfg.d4_change_ratios)
            for method, index, col in expected.pop(entry.name):
                require(
                    mean_tardiness(record["orders"]) == groups[method][index]["z"][col],
                    "Mismatch",
                )
                for part, z in enumerate(values):
                    metrics[method, col, part].append(z)
    require(not expected, "Missing D4 trials")
    rows = []
    for load in (None, 0.9, 1.2):
        chosen = [col for col in columns if load is None or cases[col]["load"] == load]
        for part, rate in enumerate(cfg.d4_arrival_rate_multipliers):
            scores = {}
            for method in lookups:
                count = CONTROLS.get(method, REPS["formal"])
                require(
                    all(len(metrics[method, i, part]) == count for i in chosen),
                    "Missing run",
                )
                scores[method] = fmean(fmean(metrics[method, i, part]) for i in chosen)
            rows.append(
                {
                    "arrival_segment": part + 1,
                    "rate_multiplier": rate,
                    "load": load or "all",
                    "cases": len(chosen),
                    **scores,
                }
            )
    write_csv(home / "formal-d4-cohorts.csv", rows)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("home", type=Path)
    print("D4 groups", len(breakdown(cli.parse_args().home)))
