"""Common cases and frozen reference programs for the post-v2 study."""
import json
import re
from pathlib import Path

from rhca.dsl.canonical import program_id
from rhca.llm import model_info, provider
from rhca.llm.transport import _open
from rhca.study import benchmark, evaluation, protocol
from rhca.util import immutable, json_digest, read_json, seed_for, write_json

SOURCE = "rhca-ds41-high-f09f479feda1-369d3b92"
METHOD = "pce-revised"
OPPONENTS = ("pce-random-cases", "random-edits", "eoh", "pce")
REPEATS = {"pilot": 5, "formal": 10}
CASE_COUNTS = {"pilot": 2, "holdout": 4}


def fresh_panel(name, trial):
    """Use a new namespace for every pilot. Holdout cases are fixed across revisions."""
    if not re.fullmatch(r"r[1-9][0-9]*", trial):
        raise ValueError("Invalid revision")
    version = trial if name == "pilot" else "reserved"
    namespace = f"{SOURCE}/independent/{version}/{name}"
    return [benchmark.case_spec(name, *cfg, i, due_factor=benchmark.calibrated()["due_factor"],
                                namespace=namespace)
            for cfg in benchmark.configurations() for i in range(CASE_COUNTS[name])]


def design_seed(phase, trial, index):
    if index not in range(REPEATS[phase]):
        raise ValueError("Invalid design index")
    return seed_for(f"{SOURCE}/redesign/{trial}/{phase}/{index}")


def case_sets(phase, trial):
    if phase == "pilot":
        return {"pilot": fresh_panel("pilot", trial)}
    if phase != "formal":
        raise ValueError(phase)
    seed_namespace = protocol.require_lock()["lock_hash"]
    return {"holdout": fresh_panel("holdout", trial),
            "confirmatory": benchmark.panel("confirmatory", lock_hash=seed_namespace),
            "generalisation": benchmark.panel("generalisation"), "tiny": benchmark.panel("tiny")}


def frozen_programs(source):
    """Every replica of each reference method, selected before seeing the new cases."""
    root = Path(source) / "collected/runs/confirmatory"
    old = read_json(root / "batch.json")
    status = read_json(Path(source) / "COMPLETE.json")
    if (old["batch_id"] != SOURCE or old["source_sha256"] != protocol.source_hash()
            or not status["verified_download"] or not status["verified"]
            or not read_json(root / "analysis/verification.json")["verified"]):
        raise ValueError("The original verified batch is required")
    rows = []
    for method in OPPONENTS:
        for index in range(10):
            record = read_json(root / "design" / method / f"run-{index:02d}" / "result.json")
            if (record["method"] != method or record["status"] != "complete"
                    or record["program_id"] != program_id(record["program"])
                    or record["seed"] != seed_for(f"{old['namespace']}/design/{method}/{index}")):
                raise ValueError(f"Unverified reference {method}/{index}")
            rows.append({key: record[key] for key in ("method", "seed", "program_id", "program")} | {"index": index})
    return {"batch_id": SOURCE, "archive_sha256": status["archive_sha256"], "runs": rows}


def run_table(root, name, cases, rows, workers):
    solvers = {}
    identity = []
    for row in rows:
        desc = {"program": row["program"]}
        if program_id(desc["program"]) != row["program_id"]:
            raise ValueError("Program hash mismatch")
        key = json_digest(desc)
        solvers[key] = desc
        identity.append({k: v for k, v in row.items() if k != "program"} | {"solver": key})
    table = evaluation._table(root, solvers, cases, workers)
    return {"panel": name, "panel_sha256": json_digest(cases),
            "cases": [evaluation.case_info(c) for c in cases], "runs": identity, "solvers": table}


def score_references(base, name, workers):
    meta = read_json(base / "plan.json")
    cases = fresh_panel(name, meta["trial"])
    frozen = read_json(base / "references.json")
    if (json_digest(frozen) != meta["reference_digest"] or frozen["batch_id"] != SOURCE
            or json_digest(cases) != meta["panels"][name] or len(frozen["runs"]) != 40):
        raise ValueError("Reference registration changed")
    result = run_table(base / "reference-cache", name, cases, frozen["runs"], workers)
    immutable(base / "reference-scores" / f"{name}.json", result)
    print(f"{name} reference scoring complete for {len(cases)} cases and 40 programs.", flush=True)


def check_service(base):
    p = provider()
    if (p.model, p.thinking, p.reasoning_effort, p.backend) != ("deepseek-flash", "enabled", "high", "chat-completions"):
        raise ValueError("Wrong research model")
    catalog = model_info(p)
    with _open(p, "https://api.deepseek.com/user/balance", None, None) as reply:
        balance = json.load(reply)
    write_json(base / "service.json", {"catalog": catalog, "model": p.model, "reasoning_effort": p.reasoning_effort,
                                      "available": balance["is_available"], "balance": balance["balance_infos"]})
    print("Provider catalog and availability checked.", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("pilot", "holdout", "service"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    protocol.require_lock()
    if args.action == "service":
        check_service(args.base)
    else:
        score_references(args.base, args.action, args.workers)
