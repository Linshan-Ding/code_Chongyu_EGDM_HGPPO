"""Cross-check every design and evaluation outcome against the transferred orders."""

import argparse
import gzip
import json
import tarfile
from collections import Counter
from pathlib import Path

from pce2.archive import ARCHIVE, check
from pce2.engine import require
from pce2.panels import REPS, SHARDS
from pce2.study import check as registration
from pce2.study import collect, complete, extras, gate, policies
from rhca.config import ROOT
from rhca.episode import OBJECTIVE, mean_tardiness, witness_path
from rhca.search.evaluation import orders_of
from rhca.study import benchmark
from rhca.util import file_hash, immutable, json_digest, read_json


def inventory(home, phase):
    _, refs, cases, stamp = registration(home, phase)
    _, proof = collect(home, phase)
    local = read_json(home / (phase + "-local.json"))
    require(
        local["verified"]
        and local["sha256"] == file_hash(home / (phase + "-records.tar.gz"))
        and local["receipts"] == len(proof["receipts"]),
        "Unverified transfer",
    )
    expected, totals = {}, Counter()

    def register(cache, spec, desc, score, events=None):
        solver, cid = json_digest(desc), spec["instance_id"]
        key = witness_path(Path(cache), solver, cid).as_posix()
        identity = json_digest([spec, desc, OBJECTIVE])
        row = (identity, solver, cid, orders_of(spec), score, events)
        require(expected.setdefault(key, row) == row, "Conflicting cache keys")
        totals["replayed" if events is not None else "design_episodes"] += 1

    for shard in range(SHARDS):
        base = "references" if phase == "pilot" else "formal-references"
        ref_table = read_json(home / "controls" / phase / f"{shard}.json")
        for row, desc in zip(ref_table["runs"], refs[shard::SHARDS], strict=True):
            result = ref_table["solvers"][row["solver"]]
            for spec, z, events in zip(
                cases, result["z"], result["events"], strict=True
            ):
                register(base, spec, {"program": desc["program"]}, z, events)
            totals["prefixes"] += 3

    dev, val = (benchmark.panel(s) for s in ("development", "validation"))
    for i in range(REPS[phase]):
        folder = home / phase / f"run-{i:02d}"
        result = read_json(folder / "result.json")
        for panel, specs in ({phase: cases} | extras(phase)).items():
            root = (
                "assessment" if phase == "pilot" else f"formal-sim/{panel}/assessment"
            )
            table = read_json(folder / (panel + ".json"))
            programs = policies(result, panel, phase)
            for row in table["runs"]:
                for spec, z, events in zip(specs, row["z"], row["events"], strict=True):
                    register(root, spec, programs[row["method"]], z, events)
                if panel == phase:
                    totals["prefixes"] += 3

        records = folder / "records"
        initial = read_json(records / "initial.json")
        baseline = {"r2": initial["default"], "kernel": stamp}
        designs = {json_digest(baseline): baseline}
        spent = 0

        def record_design(desc, specs, values):
            nonlocal spent
            for spec, z in zip(specs, values, strict=True):
                register("design", spec, desc, z)
                spent += orders_of(spec)

        record_design(baseline, dev, initial["dev"])
        record_design(baseline, val, initial["val"])
        for path in sorted(records.glob("round-*.json")):
            for key, row in read_json(path)["new"].items():
                require(
                    key == json_digest(row["program"]) and key not in designs,
                    "Wrong candidate",
                )
                designs[key] = row["program"]
                record_design(row["program"], dev, row["z"])
        validation = read_json(records / "validation.json")
        require(
            len(designs) == result["model_candidates"] + 1
            and validation["chosen"] == result["solver"]
            and len(validation["rows"]) == result["finalists"],
            "Incomplete trajectory",
        )
        for key, values in validation["rows"].items():
            record_design(designs[key], val, values)
        require(spent == result["usage"]["simulated_orders"], "Design budget mismatch")
        totals["design_orders_charged"] += spent
    return expected, totals, set(proof["receipts"])


def verify(home):
    require(gate(home)["passed"] and complete(home)["verified"], "Study not accepted")
    layout = read_json(home / "cache-layout.json")
    require(
        layout["adapter"] == file_hash(ROOT / "pce2/formal.py")
        and layout["gate"] == file_hash(home / "gate.json")
        and layout["lock"] == file_hash(home / "lock.json"),
        "Different storage routing",
    )
    receipt = check(home)
    entries, requests, totals = {}, set(), Counter()
    for phase in REPS:
        expected, counts, ids = inventory(home, phase)
        require(requests.isdisjoint(ids), "Reused request")
        requests.update(ids)
        totals.update(counts)
        for name, row in expected.items():
            require(entries.setdefault(name, row) == row, "Collision across stages")
    with tarfile.open(home / ARCHIVE, "r:") as package:
        for member in package:
            require(member.name in entries, "Unexpected episode")
            identity, solver, cid, n, z, events = entries.pop(member.name)
            data = json.loads(gzip.decompress(package.extractfile(member).read()))
            row = data["row"]
            require(
                (row["identity"], row["solver"], row["case"], row["orders"], row["z"])
                == (identity, solver, cid, n, z)
                and len(data["actions"]) == row["events"]
                and len(data["orders"]) == n
                and mean_tardiness(data["orders"]) == z
                and (events is None or row["events"] == events)
                and all(
                    order[3] == max(0, order[2] - order[1]) for order in data["orders"]
                ),
                f"Witness mismatch for {member.name}",
            )
            group = "design" if events is None else "assessment"
            totals[f"unique_{group}_episodes"] += 1
            totals[f"{group}_orders_checked"] += n
    require(not entries, "Missing order records")
    return immutable(
        home / "COMPLETE-AUDIT.json",
        {
            "batch": home.name,
            "lock": receipt["digests"]["lock"],
            "designs": REPS,
            "model": "deepseek-flash",
            "reasoning_effort": "high",
            "unique_requests": len(requests),
            **totals,
            "archive_sha256": receipt["sha256"],
            "verified": True,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("home", type=Path)
    print(verify(cli.parse_args().home))
