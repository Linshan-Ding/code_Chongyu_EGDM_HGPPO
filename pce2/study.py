"""Immutable design, assessment, verification and automatic formal-study gate."""

import argparse
from pathlib import Path
from statistics import fmean

import numpy as np
from filelock import FileLock

from pce2.engine import Ledger, assess, require
from pce2.panels import (
    CONTROLS,
    ENDPOINTS,
    METHOD,
    REPS,
    SHARDS,
    design_seed,
    inputs,
    mask,
)
from pce2.search import FOCI, ROUNDS, Context, fit
from pce_rework.panels import case_sets
from rhca.config import ROOT, raw
from rhca.llm import LiveClient, ReplayClient, provider
from rhca.study import benchmark, evaluation
from rhca.util import file_hash, immutable, json_digest, read_json

FILES = ("__init__.py", "panels.py", "policy.py", "engine.py", "search.py", "study.py")
OFF = "r2-without-replacement"
STATIC = "r2-fixed-forecast"


def source(home):
    return {
        "files": {k: file_hash(ROOT / "pce2" / k) for k in FILES},
        "reference_runner": file_hash(ROOT / "pce_rework/panels.py"),
        "plan": json_digest(read_json(home / "plan.json")),
        "cases": {
            k: json_digest(benchmark.panel(k)) for k in ("development", "validation")
        },
    }


def check(home, phase):
    plan, refs, cases = inputs(home, phase)
    reg = read_json(home / "lock.json")
    require(reg == source(home), "R2 code differs from lock")
    require(plan["budget"] == raw("study.yaml")["budget"], "Budget changed")
    require(
        plan["designs"][phase]
        == [design_seed(phase, plan["revision"], i) for i in range(REPS[phase])],
        "Design seed mismatch",
    )
    require(
        [(r["method"], r["index"]) for r in refs]
        == [(m, i) for m, n in CONTROLS.items() for i in range(n)],
        "Reference cohort mismatch",
    )
    return plan, refs, cases, json_digest(reg)


def client(plan, phase):
    p = provider()
    require(
        (p.model, p.thinking, p.reasoning_effort, p.backend)
        == ("deepseek-flash", "enabled", "high", "chat-completions"),
        "Wrong model",
    )
    return LiveClient(p, batch_id=plan["batch"] + "-" + phase)


def settings(stamp, phase, index):
    return {"revision": stamp, "phase": phase, "index": index}


def validate(folder, plan, phase, idx, stamp):
    r = read_json(folder / "result.json")
    run = read_json(folder / "run.json")
    usage = r["usage"]
    require(run["client"] == client(plan, phase).identity(), "Not registered provider")
    require(
        run["settings"] == r["settings"] == settings(stamp, phase, idx),
        "Study identity",
    )
    require(
        r["status"] == "complete"
        and r["method"] == METHOD
        and run["seed"] == r["seed"] == plan["designs"][phase][idx],
        "Wrong run",
    )
    require(
        run["budget"] == r["budget"] == plan["budget"]
        and all(0 < usage[k] <= v for k, v in plan["budget"].items()),
        "Budget check",
    )
    require(
        json_digest(r["policy"]) == r["solver"] and r["policy"]["kernel"] == stamp,
        "Wrong policy",
    )
    require(
        r["policy"]["r2"]["replace"] is True and r["model_candidates"] >= 6,
        "Empty search",
    )
    generation = int(r["origin"]["source"].split("-")[0][1:])
    row = read_json(folder / "records" / f"round-{generation}.json")["new"][r["solver"]]
    require(
        row["program"] == r["policy"] and row["origin"] == r["origin"],
        "Untraceable winner",
    )
    sealed = sorted(p.parent.name for p in (folder / "calls").glob("*/response.json"))
    require(
        usage["calls"] == len(sealed) == len(FOCI) * ROUNDS == len(r["charges"])
        and sorted(c["call"] for c in r["charges"]) == sealed
        and all(c["source"] == "provider" for c in r["charges"]),
        "Incomplete model calls",
    )
    require(
        usage["output_tokens"] == sum(c["output_tokens_charged"] for c in r["charges"]),
        "Token accounting",
    )
    return {
        "result": json_digest(r),
        "replayed": True,
        "model": run["client"]["model"],
        "receipts": len(sealed),
    }


def extras(phase):
    if phase != "formal":
        return {}
    return {
        name: cases
        for name, cases in case_sets("formal", "r1").items()
        if name != "holdout"
    }


def policies(r, panel, phase):
    desc = r["policy"]
    main = desc["r2"]
    result = {METHOD: desc}
    if panel == phase:
        result[OFF] = desc | {"r2": main | {"replace": False}}
        result[STATIC] = desc | {"r2": main | {"window": 0, "surge": 0.0}}
    return result


def design(home, phase, idx, workers):
    plan, _, specs, stamp = check(home, phase)
    if phase == "formal":
        require(gate(home)["passed"], "Pilot did not pass")
    require(idx in range(REPS[phase]), "Unregistered index")
    folder = home / phase / f"run-{idx:02d}"
    folder.mkdir(exist_ok=True, parents=True)
    service = read_json(home / "catalog.json")
    require(
        service["model"]["id"] == "deepseek-flash"
        and service["effort"] == "high"
        and service["thinking"] == "enabled",
        "Unavailable provider",
    )
    live = client(plan, phase)

    def execute(model):
        ev = Ledger(home / "design", plan["budget"]["simulated_orders"], stamp, workers)
        try:
            cases = {
                name: benchmark.panel(name) for name in ("development", "validation")
            }
            context = Context(
                folder,
                model,
                ev,
                cases,
                plan["budget"],
                plan["designs"][phase][idx],
                settings(stamp, phase, idx),
            )
            return fit(context)
        finally:
            ev.close()

    with FileLock(str(folder / ".owner.lock"), timeout=10):
        if not (folder / "result.json").exists():
            execute(live)
        r = read_json(folder / "result.json")
        print("sealed design replay", phase, idx, flush=True)
        require(execute(ReplayClient(live.identity())) == r, "Different replay result")
        immutable(folder / "verified.json", validate(folder, plan, phase, idx, stamp))
        for panel, cases in ({phase: specs} | extras(phase)).items():
            print("scoring", phase, idx, panel, flush=True)
            assess(
                home, folder, phase, panel, cases, policies(r, panel, phase), workers
            )


def audited(folder, name, cases, n, prefixes):
    data = read_json(folder / (name + ".json"))
    require(
        data["panel_sha256"] == json_digest(cases)
        and data["cases"] == [evaluation.case_info(s) for s in cases],
        "Panel mismatch",
    )
    proof = read_json(folder / (name + "-verified.json"))
    require(
        proof
        == {
            "sha256": json_digest(data),
            "schedules": len(cases) * n,
            "prefixes": prefixes,
            "errors": 0,
        },
        "Unverified evaluation",
    )
    return data


def collect(home, phase):
    plan, refs, specs, stamp = check(home, phase)
    controls = {}
    evidence = {}
    for shard in range(SHARDS):
        wanted = refs[shard::SHARDS]
        t = audited(
            home / "controls" / phase, str(shard), specs, len(wanted), 3 * len(wanted)
        )
        evidence[f"reference-{shard}"] = json_digest(t)
        for entry, ref in zip(t["runs"], wanted, strict=True):
            key = json_digest({"program": ref["program"]})
            require(
                entry
                == {k: v for k, v in ref.items() if k != "program"} | {"solver": key},
                "Reference mismatch",
            )
            record = t["solvers"][key]
            require(not record["failed"], "Failed reference assessment")
            controls[entry["method"], entry["index"]] = record
    groups = {m: [controls[m, i] for i in range(n)] for m, n in CONTROLS.items()}
    matrices = {phase: groups}
    more = extras(phase)
    requests = set()
    for i in range(REPS[phase]):
        folder = home / phase / f"run-{i:02d}"
        require(
            validate(folder, plan, phase, i, stamp)
            == read_json(folder / "verified.json"),
            "Unverified design",
        )
        r = read_json(folder / "result.json")
        evidence[f"design-{i}"] = json_digest(r)
        for item in r["charges"]:
            response = read_json(folder / "calls" / item["call"] / "response.json")[
                "receipt"
            ]
            req = response["request_id"]
            require(
                req
                and req not in requests
                and response["logical_request_hash"] == item["request_hash"]
                and response["batch_id"] == plan["batch"] + "-" + phase
                and response["reasoning_effort"] == "high"
                and response["thinking"] == "enabled"
                and response["model"] == "deepseek-flash",
                "Wrong receipt",
            )
            requests.add(req)
        for panel, cases in ({phase: specs} | more).items():
            expected = policies(r, panel, phase)
            data = audited(
                folder,
                panel,
                cases,
                len(expected),
                3 * len(expected) if panel == phase else 0,
            )
            evidence[f"{panel}-{i}"] = json_digest(data)
            for (m, desc), row in zip(expected.items(), data["runs"], strict=True):
                require(
                    row["method"] == m and row["solver"] == json_digest(desc),
                    "Wrong assessment identity",
                )
                require(
                    len(row["z"]) == len(cases)
                    and np.isfinite(row["z"]).all()
                    and min(row["z"]) >= 0,
                    "Missing outcomes",
                )
                matrices.setdefault(panel, {}).setdefault(m, []).append(row)
    for m, rows in groups.items():
        require(
            len(rows) == (CONTROLS.get(m) or REPS[phase])
            and all(
                len(r["z"]) == len(specs)
                and np.isfinite(r["z"]).all()
                and min(r["z"]) >= 0
                for r in rows
            ),
            "Incomplete primary results",
        )
    return matrices, {
        "evidence": evidence,
        "stamp": stamp,
        "receipts": sorted(requests),
        "cases": [evaluation.case_info(s) for s in specs],
    }


def decision(groups, cases):
    decisions = {}
    require(set(groups) == set(CONTROLS) | {METHOD, OFF, STATIC}, "Missing groups")
    for key in ENDPOINTS:
        cols = mask(cases, key)
        require(
            len(cols) == {"main": 72, "d4": 48, "generalisation": 60}[key], "Pilot size"
        )
        values = {
            m: [fmean(row["z"][i] for i in cols) for row in rows]
            for m, rows in groups.items()
        }
        require(
            all(
                len(v) == CONTROLS.get(m, 5) and np.isfinite(v).all()
                for m, v in values.items()
            ),
            "Pilot rows",
        )
        means = {k: fmean(v) for k, v in values.items()}
        best = min(CONTROLS, key=means.get)
        wins = sum(v < means[best] for v in values[METHOD])
        decisions[key] = {
            "means": means,
            "best": best,
            "wins": wins,
            "new": values[METHOD],
            "passed": means[METHOD] < means[best] and wins >= 3,
        }
    return {
        "decisions": decisions,
        "passed": all(t["passed"] for t in decisions.values()),
    }


def gate(home):
    data, audit = collect(home, "pilot")
    decision_record = decision(data["pilot"], audit["cases"])
    return immutable(
        home / "gate.json",
        decision_record | {"audit": json_digest(audit), "stamp": audit["stamp"]},
    )


def complete(home):
    require(gate(home)["passed"], "Not authorized")
    _, audit = collect(home, "formal")
    _, previous = collect(home, "pilot")
    require(
        set(audit["receipts"]).isdisjoint(previous["receipts"]), "Pilot reply reused"
    )
    return immutable(
        home / "complete.json",
        {"audit": json_digest(audit), "stamp": audit["stamp"], "verified": True},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("pilot", "formal", "gate", "complete"))
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--index", type=int)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    if args.action in REPS:
        design(args.base, args.action, args.index, args.workers)
    elif args.action == "gate":
        print("pilot passed", gate(args.base)["passed"])
    else:
        print("verified", complete(args.base)["verified"])
