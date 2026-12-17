"""Isolated, hash-locked revision. The formal path recomputes the pilot decision."""
import argparse
import math
from pathlib import Path
from statistics import fmean

from filelock import FileLock

from rhca.config import ROOT, raw
from rhca.dsl.canonical import program_id
from rhca.llm import LiveClient, ReplayClient, provider
from rhca.search.common import Run
from rhca.search.evaluation import Evaluator
from rhca.study import benchmark, evaluation, exact, protocol, verify
from rhca.util import file_hash, immutable, json_digest, read_json
from pce_rework.method import FOCI, ROUNDS, design
from pce_rework.panels import (METHOD, OPPONENTS, REPEATS, case_sets, design_seed, fresh_panel,
                               run_table, score_references)

MODULES = ["__init__.py", "panels.py", "method.py", "study.py"]
CONTROL = "matched-single"


def require(test, message):
    if not test:
        raise ValueError(message)


def registration(base):
    plan = read_json(base / "plan.json")
    protocol.require_lock()
    require(protocol.source_hash() == plan["original_source"], "Changed original code")
    require(plan["budget"] == raw("study.yaml")["budget"], "Changed budgets")
    hashes = {m: file_hash(ROOT / "pce_rework" / m) for m in MODULES}
    require(hashes["panels.py"] == plan["panel_code"], "Changed panel code")
    require(plan["references"] == list(OPPONENTS), "Changed comparators")
    for phase, n in REPEATS.items():
        seeds = [design_seed(phase, plan["trial"], i) for i in range(n)]
        require(plan["design_seeds"][phase] == seeds, "Changed design seeds")
    cases = {k: benchmark.panel(k) for k in ("development", "validation")}
    return dict(algorithm=METHOD, files=hashes, plan=json_digest(plan),
                design_cases={k: json_digest(v) for k, v in cases.items()})


def checked_plan(base):
    reg = read_json(base / "registration.json")
    require(reg == registration(base), "Revision differs from frozen registration")
    plan = read_json(base / "plan.json")
    require(plan["batch"] == base.name, "Batch directory mismatch")
    return plan, json_digest(reg)


def directory(base, phase, index):
    return base / phase / f"run-{index:02d}"


def client(plan, phase):
    p = provider()
    require((p.model, p.thinking, p.reasoning_effort, p.backend)
            == ("deepseek-flash", "enabled", "high", "chat-completions"), "Wrong research model")
    return LiveClient(p, batch_id=plan["batch"] + "-" + phase)


def verify_result(folder, result, plan, phase, index, stamp):
    identity = read_json(folder / "run.json")
    budget = plan["budget"]
    require(identity["client"] == client(plan, phase).identity(), "Client mismatch")
    require(identity["settings"] == {"registration": stamp, "phase": phase}, "Registration mismatch")
    require(result["status"] == "complete" and result["method"] == METHOD and
            result["seed"] == plan["design_seeds"][phase][index] == identity["seed"], "Run identity")
    require(result["program_id"] == program_id(result["program"]), "Program mismatch")
    require(result["budget"] == budget and result["calls"] == ROUNDS * len(FOCI) <= budget["calls"]
            and result["tokens"]["output_tokens_charged"] <= budget["output_tokens"]
            and result["ledger"]["simulated_orders"] <= budget["simulated_orders"], "Budget or call mismatch")
    require(result["valid_edits"] > 0 and result["complexity"]["leaves"] <= 3, "Invalid program search")
    sealed = sorted(p.parent.name for p in (folder / "calls").glob("*/response.json"))
    charges = result["charges"]
    require(len(sealed) == result["calls"] and sealed == sorted(c["call"] for c in charges)
            and all(c["source"] == "provider" for c in charges), "Missing provider receipts")
    return {"registration": stamp, "result": json_digest(result), "calls": len(sealed),
            "replay": True, "budget": True}


def fit(base, phase, index, workers, plan, stamp):
    folder = directory(base, phase, index)
    folder.mkdir(exist_ok=True, parents=True)
    cases = {k: benchmark.panel(k) for k in ("development", "validation")}
    budget = plan["budget"]
    live = client(plan, phase)

    def execute(model):
        ev = Evaluator(base / "design-cache", budget["simulated_orders"], workers=workers, log_cache=800)
        try:
            ctx = Run(folder, METHOD, {"registration": stamp, "phase": phase},
                      plan["design_seeds"][phase][index], budget, model, ev, cases)
            return design(ctx)
        finally:
            ev.close()

    with FileLock(str(folder / ".owner.lock"), timeout=10):
        path = folder / "result.json"
        if not path.is_file():
            execute(live)
        stored = read_json(path)
        print("checking sealed design", phase, index, flush=True)
        require(execute(ReplayClient(live.identity())) == stored, "Replay mismatch")
        checks = verify_result(folder, stored, plan, phase, index, stamp)
        immutable(folder / "verified.json", checks)
        return stored


def entries(result, index, compare_single):
    rows = [dict(method=METHOD, seed=result["seed"], index=index,
                 program_id=result["program_id"], program=result["program"])]
    if compare_single:
        pid = result["single_program_id"]
        rows.append(dict(method=CONTROL, seed=result["seed"], index=index,
                         program_id=pid, program=result["programs"][pid]))
    return rows


def table_check(table, rows, cases, name, plan):
    require(table["panel"] == name and table["panel_sha256"] == plan["panels"][name] == json_digest(cases)
            and table["cases"] == [evaluation.case_info(c) for c in cases], "Panel mismatch")
    expected = []
    for row in rows:
        require(program_id(row["program"]) == row["program_id"], "Program id")
        key = json_digest({"program": row["program"]})
        expected.append({k: v for k, v in row.items() if k != "program"} | {"solver": key})
        data = table["solvers"][key]
        require(not data["failed"] and len(data["z"]) == len(cases) and
                all(v is not None and math.isfinite(v) and v >= 0 for v in data["z"]), "Invalid episode")
    require(expected == table["runs"] and set(table["solvers"]) == {r["solver"] for r in expected},
            "Different programs or incomplete table")


def audit(root, table, rows, cases, name, plan, workers):
    table_check(table, rows, cases, name, plan)
    programs = {json_digest({"program": r["program"]}): {"program": r["program"]} for r in rows}
    jobs = [(str(root), spec, desc, z) for key, desc in programs.items()
            for spec, z in zip(cases, table["solvers"][key]["z"], strict=True)]
    problems = [err for err in verify._map(verify._replay_episode, jobs, workers) if err]
    require(not problems, f"Replay failed {problems[:2]}")
    checks = []
    if name in ("holdout", "pilot"):
        checks = [(desc, spec) for desc in programs.values() for spec in cases[::len(cases)//3][:3]]
        errors = [err for err in verify._map(verify._causal, checks, workers) if err]
        require(not errors, f"Future information check failed {errors[:2]}")
    if name == "tiny":
        bounds = exact.bounds()
        require(all(z >= bounds[spec["instance_id"]]["lower_bound"] - 1e-6 for _, spec, _, z in jobs),
                "Tiny lower bound violated")
    return {"digest": json_digest(table), "replayed": len(jobs), "causality": len(checks), "failures": 0}


def run_design(base, phase, index, workers):
    plan, stamp = checked_plan(base)
    require(index in range(REPEATS[phase]), "Unexpected index")
    if phase == "formal":
        require(gate(base)["passed"], "Pilot failed. Formal work is blocked.")
    result = fit(base, phase, index, workers, plan, stamp)
    folder = directory(base, phase, index)
    root = base / "evaluation-cache"
    for name, cases in case_sets(phase, plan["trial"]).items():
        require(json_digest(cases) == plan["panels"][name], "Unexpected panel")
        print("scoring", phase, index, name, flush=True)
        rows = entries(result, index, name in ("pilot", "holdout"))
        path = folder / (name + ".json")
        table = immutable(path, run_table(root, name, cases, rows, workers))
        checks = audit(root, table, rows, cases, name, plan, workers)
        immutable(folder / (name + "-verified.json"), checks)
        print("verified", phase, index, name, checks, flush=True)


def references(base, name, workers):
    plan, _ = checked_plan(base)
    if name == "holdout":
        require(gate(base)["passed"], "Holdout remains sealed")
    path = base / "reference-scores" / (name + ".json")
    if not path.exists():
        score_references(base, name, workers)
    rows = read_json(base / "references.json")["runs"]
    checks = audit(base / "reference-cache", read_json(path), rows, fresh_panel(name, plan["trial"]),
                   name, plan, workers)
    immutable(path.with_name(name + "-verified.json"), checks)
    print("reference audit", name, checks, flush=True)


def checked_table(folder, rows, cases, name, plan):
    table = read_json(folder / (name + ".json"))
    table_check(table, rows, cases, name, plan)
    check = read_json(folder / (name + "-verified.json"))
    n = len(table["solvers"])
    require(check == {"digest": json_digest(table), "replayed": len(cases)*n, "failures": 0,
                      "causality": 3*n if name in ("pilot", "holdout") else 0}, "Missing schedule checks")
    return table


def collect(base, phase):
    plan, stamp = checked_plan(base)
    cases = case_sets(phase, plan["trial"])
    name = "pilot" if phase == "pilot" else "holdout"
    ref = read_json(base / "references.json")
    require(json_digest(ref) == plan["reference_digest"], "Changed references")
    tables = {panel: [] for panel in cases}
    tables[name].append(checked_table(base / "reference-scores", ref["runs"], cases[name], name, plan))
    for i in range(REPEATS[phase]):
        folder = directory(base, phase, i)
        result = read_json(folder / "result.json")
        require(verify_result(folder, result, plan, phase, i, stamp) == read_json(folder / "verified.json"),
                "Missing design checks")
        for panel, specs in cases.items():
            rows = entries(result, i, name == panel)
            tables[panel].append(checked_table(folder, rows, specs, panel, plan))
    return tables


def matrices(tables):
    values = {}
    for table in tables:
        for row in table["runs"]:
            values.setdefault(row["method"], []).append(table["solvers"][row["solver"]]["z"])
    return values


def decision(data):
    require(set(data) == {METHOD, CONTROL, *OPPONENTS}, "Missing comparator")
    require(all(len(rows) == (5 if key in (METHOD, CONTROL) else 10) and
                all(len(row) == 48 and all(math.isfinite(z) for z in row) for row in rows)
                for key, rows in data.items()), "Pilot incomplete")
    means = {m: fmean(map(fmean, rows)) for m, rows in data.items()}
    best = min(OPPONENTS, key=means.get)
    pilots = list(map(fmean, data[METHOD]))
    below = sum(v < means[best] for v in pilots)
    return dict(means=means, best=best, pilots=pilots, below_best=below,
                passed=means[METHOD] < means[best] and below >= 3)


def gate(base):
    tables = collect(base, "pilot")["pilot"]
    report = decision(matrices(tables))
    report.update(registration=json_digest(read_json(base / "registration.json")),
                  score_digests=[json_digest(t) for t in tables], verified=True)
    return immutable(base / "pilot-gate.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("pilot", "formal", "gate", "audit", "holdout", "complete"))
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--index", type=int)
    args = cli.parse_args()
    if args.action in REPEATS:
        run_design(args.base, args.action, args.index, args.workers)
    elif args.action in ("audit", "holdout"):
        references(args.base, "pilot" if args.action == "audit" else "holdout", args.workers)
    elif args.action == "gate":
        print(gate(args.base), flush=True)
    else:
        require(gate(args.base)["passed"], "No permission to score formal")
        complete = collect(args.base, "formal")
        immutable(args.base / "formal-verified.json",
                  {k: [json_digest(t) for t in v] for k, v in complete.items()})
        print("complete", list(complete), flush=True)
