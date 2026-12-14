"""Audit the already sealed R2 formal experiment. No simulation or model calls.

The OFF vs. archived comparisons are exploratory. OFF disables the replacement
operator in the original winners. It does not refit or align the policy classes.
"""

import argparse
import gzip
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from pce2.analysis import measures, write_csv
from pce2.archive import ARCHIVE
from pce2.engine import require
from pce2.panels import CONTROLS, ENDPOINTS, METHOD, mask
from pce2.study import OFF, check, collect
from rhca.episode import instance, witness_path
from rhca.study import statistics as stats
from rhca.util import file_hash, immutable, json_digest, read_json, seed_for


def replacements(initial, actions):
    """Count incoming assignments to slots vacated in the same event.

    Targets in transit remain reserved. The accepted simulator has already
    checked legality. No simulation times or hidden orders are needed here.
    """
    positions = [list(row) for row in initial]
    counts = Counter()
    for gate, people, robots, _ in actions:
        if not gate:
            require(not (people or robots), "Movement despite closed gate")
            continue
        counts["reconfigurations"] += 1
        for role, slots, moves in zip(
            ("worker", "robot"), positions, (people, robots), strict=True
        ):
            vacated = {}
            for rid, target in moves:
                old = slots[rid]
                if old is not None and old >= 0 and old != target:
                    vacated[old] = target
                if target < 0:
                    counts["detachments"] += 1
                elif target in vacated:
                    counts[role] += 1
                    if vacated[target] == -1:
                        counts["explicit"] += 1
                slots[rid] = target
    return counts


def action_audit(home, groups):
    _, refs, specs, _ = check(home, "formal")
    starts = {}
    for spec in specs:
        case, _ = instance(spec)
        starts[spec["instance_id"]] = (
            case.initial_worker_cell,
            case.initial_robot_cell,
        )
    expected = defaultdict(list)
    controls = {
        (r["method"], r["index"]): json_digest({"program": r["program"]}) for r in refs
    }
    for method in (*CONTROLS, METHOD, OFF):
        root = Path(
            "formal-references"
            if method in CONTROLS
            else "formal-sim/formal/assessment"
        )
        for i, row in enumerate(groups[method]):
            key = controls[method, i] if method in CONTROLS else row["solver"]
            for j, spec in enumerate(specs):
                cid = spec["instance_id"]
                name = witness_path(root, key, cid).as_posix()
                expected[name].append((method, i, j, key, cid))
    total = defaultdict(Counter)
    with tarfile.open(home / ARCHIVE, "r:") as tar:
        for member in tar:
            if member.name not in expected:
                continue
            item = json.loads(gzip.decompress(tar.extractfile(member).read()))
            live = item["row"]
            for method, i, j, key, cid in expected.pop(member.name):
                source = groups[method][i]
                require(
                    (live["solver"], live["case"], live["z"], len(item["actions"]))
                    == (key, cid, source["z"][j], source["events"][j]),
                    "Incorrect witness",
                )
                record = replacements(starts[cid], item["actions"])
                if method in (METHOD, OFF):
                    require(
                        record["explicit"] == source["replacements"][j],
                        "Incorrect replacements",
                    )
                    record["deferrals"] += source["deferred"][j]
                record["episodes"] += 1
                record["episodes_with_replacement"] += int(
                    record["worker"] + record["robot"] > 0
                )
                total[method].update(record)
    require(not expected, "Missing schedules")
    result = []
    for m in (*CONTROLS, METHOD, OFF):
        row = total[m]
        require(row["episodes"] == len(groups[m]) * len(specs), "Missing designs")
        result.append(
            {
                "method": m,
                "designs": len(groups[m]),
                "episodes": row["episodes"],
                "reconfigurations": row["reconfigurations"],
                "detachments": row["detachments"],
                "worker_replacements": row["worker"],
                "robot_replacements": row["robot"],
                "explicit_replacements": row["explicit"],
                "episodes_with_replacement": row["episodes_with_replacement"],
                "deferred_choices": row["deferrals"] if m in (METHOD, OFF) else None,
            }
        )
    return result


def sensitivity(groups, cases):
    results = []
    for endpoint in ENDPOINTS:
        cols = mask(cases, endpoint)
        x = measures(groups, cols)
        strata = stats.strata_of([cases[i] for i in cols])
        best = min(CONTROLS, key=lambda m: x[m].mean())
        for m in CONTROLS:
            c = stats.contrast(
                x[OFF],
                x[m],
                strata,
                samples=20000,
                seed=seed_for(f"r2-sensitivity/{endpoint}/{m}"),
            )
            results.append(
                {
                    "endpoint": endpoint,
                    "control": m,
                    "best_control": m == best,
                    "r2_full": float(x[METHOD].mean()),
                    "r2_off": c.pop("mean_a"),
                    "control_mean": c.pop("mean_b"),
                    "difference_off_minus_control": c.pop("difference"),
                    "relative_off_minus_control": c.pop("relative_difference"),
                    **c,
                }
            )
    for row, adjusted in zip(
        results, stats.holm([r["p_value"] for r in results]), strict=True
    ):
        row["holm_p_18_exploratory"] = adjusted
    return results


def audit(home):
    accepted = read_json(home / "COMPLETE-AUDIT.json")
    proof = read_json(home / "complete.json")
    require(
        accepted["verified"]
        and proof["verified"]
        and file_hash(home / ARCHIVE) == accepted["archive_sha256"],
        "Unverified original study",
    )
    data, evidence = collect(home, "formal")
    require(proof["audit"] == json_digest(evidence), "Changed outcomes")
    output = home / "fairness"
    output.mkdir(exist_ok=True)
    counts = action_audit(home, data["formal"])
    results = sensitivity(data["formal"], evidence["cases"])
    immutable(
        output / "audit.json",
        {
            "scope": "Post hoc sensitivity only. Not equal action spaces or retrained controls.",
            "formal": proof["audit"],
            "archive": accepted["archive_sha256"],
            "counts": counts,
            "comparisons": results,
        },
    )
    write_csv(output / "actions.csv", counts)
    write_csv(output / "sensitivity.csv", results)
    for r in counts:
        print(
            r["method"],
            r["episodes"],
            r["worker_replacements"],
            r["robot_replacements"],
            flush=True,
        )
    for r in results:
        if r["best_control"]:
            print(
                r["endpoint"],
                r["control"],
                *(
                    round(r[k], 6)
                    for k in (
                        "r2_off",
                        "control_mean",
                        "ci95_low",
                        "ci95_high",
                        "holm_p_18_exploratory",
                    )
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    audit(parser.parse_args().home)
