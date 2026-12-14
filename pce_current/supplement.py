"""Read the selected trajectories from the sealed study and its CPU supplement."""

import gzip
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path

from pce2.archive import ARCHIVE
from pce2.engine import require
from pce2.fairness import replacements
from pce2.panels import REPS
from pce2.study import check, extras
from pce_current.policy import METHOD, disabled, validate
from rhca.episode import OBJECTIVE, instance, mean_tardiness, witness_path
from rhca.search.evaluation import orders_of
from rhca.study.evaluation import FIELDS
from rhca.util import file_hash, json_digest, read_json

MEASUREMENTS = (
    *FIELDS,
    "moves",
    "pressure_events",
    "replacements",
    "deferred",
    "trace",
)


def verify_archives(home, archive, accepted):
    """Compare the submitted source with its plan, independently of the current code."""
    plan = read_json(archive / "supplement-plan.json")
    with tarfile.open(archive / "norep-supplement.tar.gz", "r:gz") as package:
        submitted = {
            member.name.removeprefix("code/"): hashlib.sha256(
                package.extractfile(member).read()
            ).hexdigest()
            for member in package
            if member.isfile()
        }
    receipt = read_json(archive / "supplement/receipt.json")
    previous = read_json(archive / "analysis.json")
    require(
        plan["source"] == previous["source"] == home.name
        and plan["files"] == submitted
        and plan["n"] == receipt["episodes"] == 3360
        and plan["shards"] == len(receipt["sha256"]) == 6
        and previous["supplement"] == receipt,
        "Different supplement or school source",
    )
    study_tar = home / ARCHIVE
    require(file_hash(study_tar) == accepted["archive_sha256"], "Study archive changed")
    supplements = []
    for shard in range(plan["shards"]):
        path = archive / "supplement" / f"witness-{shard}.tar"
        require(file_hash(path) == receipt["sha256"][path.name], "Supplement changed")
        supplements.append(path)
    return [study_tar], supplements


def selected_profiles(home, phase):
    profiles = []
    for index in range(REPS[phase]):
        result = read_json(home / phase / f"run-{index:02d}" / "result.json")
        policy = disabled(result["policy"])
        validate(policy["r2"])
        profiles.append({"seed": result["seed"], "policy": policy})
    return profiles


def check_trajectory(data, spec, desc, initial):
    """Verify the selected solver, orders and actual same-event resource changes."""
    validate(desc["r2"])
    row = data["row"]
    require(
        row["case"] == spec["instance_id"]
        and row["solver"] == json_digest(desc)
        and row["identity"] == json_digest([spec, desc, OBJECTIVE]),
        "Wrong policy or case",
    )
    orders = data["orders"]
    require(
        len(orders) == row["orders"] == orders_of(spec)
        and all(z == max(0, c - d) for _, d, c, z in orders)
        and mean_tardiness(orders) == row["z"],
        "Order mismatch",
    )
    actions = data["actions"]
    counts = replacements(initial, actions)
    require(
        len(actions) == row["events"]
        and row["deferred"] == row["replacements"] == 0
        and counts["worker"] == counts["robot"] == counts["detachments"] == 0
        and all(len(w) + len(r) <= 2 for _, w, r, _ in actions),
        "Replacement, voluntary waiting or invalid movement in selected schedule",
    )
    counts.update(
        episodes=1, orders=len(orders), events=len(actions), deferred=row["deferred"]
    )
    return counts


def selected_episodes(home, archive, accepted, profiles, original):
    """Use the main archive when the solver matches, otherwise its saved supplement."""
    archives = verify_archives(home, archive, accepted)
    panels = {phase: check(home, phase)[2] for phase in REPS} | extras("formal")
    wanted = [{}, {}]
    starts = {}
    tables, tallies = {}, {}
    for panel, specs in panels.items():
        phase = "pilot" if panel == "pilot" else "formal"
        tables[panel] = []
        tallies[panel] = Counter()
        for spec in specs:
            case = instance(spec)[0]
            starts[panel, spec["instance_id"]] = (
                case.initial_worker_cell,
                case.initial_robot_cell,
            )
        for i, profile in enumerate(profiles[phase]):
            desc = profile["policy"]
            key = json_digest(desc)
            old = original[phase][i]
            direct = panel == phase and old["solver"] == key
            require(phase != "pilot" or direct, "No matching pilot trajectories")
            root = (
                ("assessment" if phase == "pilot" else "formal-sim/formal/assessment")
                if direct
                else panel
            )
            row = {
                "method": METHOD,
                "solver": key,
                "source": "study" if direct else "supplement",
                **{f: [None] * len(specs) for f in MEASUREMENTS},
            }
            tables[panel].append(row)
            for col, spec in enumerate(specs):
                path = witness_path(Path(root), key, spec["instance_id"]).as_posix()
                expected = wanted[int(not direct)]
                require(path not in expected, "Duplicate selected schedule")
                expected[path] = (panel, i, col, desc)
    for paths, expected in zip(archives, wanted, strict=True):
        for path in paths:
            with tarfile.open(path, "r:") as package:
                for member in package:
                    if member.name not in expected:
                        continue
                    panel, i, col, desc = expected.pop(member.name)
                    spec = panels[panel][col]
                    require(member.isfile(), "Invalid archive member")
                    data = json.loads(
                        gzip.decompress(package.extractfile(member).read())
                    )
                    counts = check_trajectory(
                        data, spec, desc, starts[panel, spec["instance_id"]]
                    )
                    row = tables[panel][i]
                    tallies[panel].update(counts)
                    tallies[panel][row["source"]] += 1
                    if row["source"] == "study":
                        source = original[panel][i]
                        require(
                            data["row"]["z"] == source["z"][col]
                            and data["row"]["events"] == source["events"][col],
                            "Different original result",
                        )
                    for field in MEASUREMENTS:
                        row[field][col] = data["row"][field]
        require(not expected, "Missing selected schedules")
    return tables, {
        panel: {
            field: tally[field]
            for field in (
                "study",
                "supplement",
                "episodes",
                "orders",
                "events",
                "reconfigurations",
                "worker",
                "robot",
                "detachments",
                "deferred",
            )
        }
        for panel, tally in tallies.items()
    }
