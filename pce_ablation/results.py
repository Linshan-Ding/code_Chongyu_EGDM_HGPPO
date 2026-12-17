"""Verify the paired component study and reproduce frozen schedules offline."""

import csv
import gzip
import json
import math
import re
from pathlib import Path

from pce2.engine import require
from pce_ablation.policy import EDITS, VARIANTS, simulate
from pce_ablation.runner import FIELDS, TEST, inputs, original, parameters
from pce_current.dataset import PUBLIC
from rhca.util import file_hash, json_digest, packed_read, read_json, write_json

OUT = PUBLIC / "ablation"
FILE = "measurements.json.gz"
N = 10


def check_trial(data, panels, plan, index, record):
    require(set(record) == {"plan", "index", "a0", "scores"}, "Unexpected trial fields")
    parent, key = original(data, index)
    parameters(data, index, "A5", parent)
    require(
        record["plan"] == json_digest(plan)
        and record["index"] == index
        and key == record["a0"],
        "Wrong design or inputs",
    )
    require(set(record["scores"]) == set(VARIANTS), "Invalid set of variants")
    for arm, groups in record["scores"].items():
        require(set(groups) == set(TEST), "Incomplete test panels")
        for name, values in groups.items():
            n = len(panels[name])
            require(
                set(values) == set(FIELDS)
                and all(len(v) == n for v in values.values()),
                "Incomplete measurements",
            )
            for field, series in values.items():
                if field == "trace":
                    require(
                        all(re.fullmatch("[0-9a-f]{64}", x) for x in series),
                        "Invalid trace",
                    )
                else:
                    require(
                        all(math.isfinite(x) and x >= 0 for x in series),
                        "Invalid score",
                    )
            require(
                min(values["events"]) > 0 and max(values["tardy"]) <= 1,
                "Invalid outcomes",
            )
            require(
                not any(values["replacements"]) and not any(values["deferred"]),
                "Illegal action",
            )
            if arm == "A2":
                require(not any(values["pressure_events"]), "Adaptation active")


def verify(records, context):
    data, panels, plan = context
    require(len(records) == N, "Need ten paired designs")
    for i, trial in enumerate(records):
        check_trial(data, panels, plan, i, trial)
    return records


def values(trial, data, arm, name):
    if arm == "A0":
        return data["panels"][name]["solvers"][trial["a0"]]
    return trial["scores"][arm][name]


def replay(records, context, index, arm, name, j):
    data, panels, _ = context
    require(index in range(N) and j in range(len(panels[name])), "Index out of range")
    trial = records[index]
    p = parameters(data, index, arm, original(data, index)[0])
    case = panels[name][j]
    row = simulate(arm, p, case)["row"]
    expected = values(trial, data, arm, name)
    require(
        all(row[k] == expected[k][j] for k in FIELDS if not k.endswith("_ms")),
        "Replay differs from the recorded outcome",
    )
    return {
        "arm": arm,
        "index": index,
        "panel": name,
        "case": row["case"],
        "seed": case["seed"],
        "z": row["z"],
        "trace": row["trace"],
    }


def export(records, context, path):
    data, panels, _ = context
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            ["arm", "index", "panel", "position", "instance_id", "case_seed", *FIELDS]
        )
        for i, trial in enumerate(records):
            for a in EDITS:
                for name in TEST:
                    metrics = values(trial, data, a, name)
                    for j, case in enumerate(panels[name]):
                        writer.writerow(
                            [
                                a,
                                i,
                                name,
                                j,
                                case["instance_id"],
                                case["seed"],
                                *(metrics[k][j] for k in FIELDS),
                            ]
                        )


def manifest(records, context, digest):
    data, panels, plan = context
    total = sum(len(panels[p]) for p in TEST) * len(records)
    return {
        "schema": 1,
        "sha256": digest,
        "plan": plan,
        "designs_per_arm": N,
        "matched_simulated_orders": sum(u["simulated_orders"] for u in data["design_usage"]["formal"]),
        "reused_A0": total,
        "variant_observations": total * len(VARIANTS),
        "total_observations": total * len(EDITS),
        "comparisons": len(VARIANTS) * len(plan["primary"]),
    }


def assemble(root, out=OUT):
    """Build the portable archive only from the entire verified batch."""
    context = inputs()
    records = verify(
        [packed_read(root / f"trial-{i}.json.gz") for i in range(N)], context
    )
    raw = json.dumps(records, separators=(",", ":"), allow_nan=False).encode()
    out.mkdir(parents=True, exist_ok=True)
    (out / FILE).write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    write_json(out / "manifest.json", manifest(records, context, file_hash(out / FILE)))
    return records, context


def load(out=OUT):
    context = inputs()
    meta = read_json(out / "manifest.json")
    digest = file_hash(out / FILE)
    require(meta["sha256"] == digest, "Unexpected result file")
    records = verify(packed_read(out / FILE), context)
    require(meta == manifest(records, context, digest), "Incorrect manifest")
    return records, context
