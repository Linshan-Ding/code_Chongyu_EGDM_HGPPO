#!/usr/bin/env python3
"""Re-simulate deployed programs on the test panel and record what their schedules do.

This script is bound to the code and data of the first study (v1): run it on commit 1dde96e (archive/v1/README.md).

Nothing is designed, tuned or selected here, and no language model is called. Each deployed program is run again on
the registered test cases. The mean tardiness of a case must reproduce the published value; a case that does not is
marked, and `make_tables.py` refuses a method with such a case. The run then yields what the published files do not
hold: how often resources are relocated, how long they are in transit and which execution mode each operation uses.

`Fixed-ATC` is a reference, not a compared method. It is the fixed-layout ATC rule of the code base
(`agent/baselines/rules.py`), which keeps the initial layout and never relocates, with the look-ahead parameter of
the deployed Urgent-ATC. It was not tuned and it has no published values.

The analysis was made after the test results were known, so it is exploratory. The script reads `outputs/` and
writes only `paper_assets/derived/schedule-stats.csv`. Rows already in that file are kept, so an interrupted run
resumes where it stopped.

Usage, from the repository root:
    python paper_assets/scripts/schedule_stats.py --workers 4
    python paper_assets/scripts/schedule_stats.py --methods PCE Fixed-ATC --sizes S --limit 6
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "paper_assets" / "derived" / "schedule-stats.csv"
FIRST = ROOT / "outputs" / "formal-v4" / "formal"
SECOND = ROOT / "outputs" / "pce-ablation-v1"

# Paper name -> name in the published files. Fixed-ATC has no published values.
PUBLISHED = {"PCE": "pce-incumbent-only", "EoH": "eoh", "EvoDR": "evodr", "Urgent-ATC": "Urgent-ATC",
             "Periodic-ATC": "Periodic-ATC", "RH-ALNS": "RH-ALNS"}
METHODS = (*PUBLISHED, "Fixed-ATC")
DEFAULT = ("PCE", "EoH", "EvoDR", "Urgent-ATC", "Periodic-ATC", "Fixed-ATC")
EPS = 1e-8  # tolerance of agent/formal/protocol.py
FIELDS = ("method", "case", "run", "setting", "size", "scenario", "load", "relocation", "mean_tardiness", "published",
          "reproduced", "orders", "operations", "events", "reconfigurations", "moves", "moves_worker", "moves_robot",
          "moves_cross_stage", "unconfigured", "transit_minutes", "makespan", "resources", "busy_minutes", "ops_H",
          "ops_R", "ops_HR", "minutes_H", "minutes_R", "minutes_HR", "tardy_orders", "flow_time", "max_tardiness")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def setup():
    """Registered test cases, deployed descriptors and published per-case values."""
    from reproducibility.paper import verified_deployment, verified_inputs

    reg, frozen, _, _ = verified_inputs()
    descs = {"PCE": [verified_deployment(frozen, reg)["descriptor"]]}
    for name in ("EoH", "EvoDR", "Urgent-ATC", "Periodic-ATC"):
        descs[name] = [read_json(FIRST / "deployment" / f"{PUBLISHED[name]}.json")["descriptor"]]
    descs["RH-ALNS"] = [read_json(p)["descriptor"] for p in sorted((FIRST / "deployment").glob("RH-ALNS*.json"))]
    descs["Fixed-ATC"] = [{"method": "Fixed-ATC", "unit": True, "seed": 0,
                           "parameters": dict(descs["Urgent-ATC"][0]["parameters"])}]
    published: dict[tuple[str, str], float] = {}
    for path, names in ((SECOND / "blind" / "deployment-cases.csv", ("PCE",)),
                        (FIRST / "blind" / "per-case.csv", ("EoH", "EvoDR", "Urgent-ATC", "Periodic-ATC", "RH-ALNS"))):
        wanted = {PUBLISHED[n]: n for n in names}
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["method"] in wanted:
                    published[wanted[row["method"]], row["case"]] = float(row["mean_tardiness"])
    return reg["panels"]["blind"], descs, published


def episode(task):
    """One episode of one program on one case; returns the statistics of its schedule."""
    return run(*task)


def run(name, desc, spec, probe=None):
    """Simulate one program on one case. `probe(policy, events)` may add columns read from the policy after the episode."""
    import torch

    from agent.formal.protocol import avg_tardiness
    from agent.formal.simulation import configuration, instance, solver, terminal
    from agent.paper.policies import Policy
    from environment.env import AssemblyEnv
    from environment.masks import validate_composite_action

    with torch.inference_mode():
        case, _ = instance(spec)
        options, cfg = configuration()
        env = AssemblyEnv(cfg)
        env.reset(case)
        if desc.get("method") == "Fixed-ATC":
            policy = Policy("Fixed-ATC", {**options, **desc["parameters"]}, 0)
            policy.reset(env)
        else:
            policy = solver(ROOT, desc, env)
        stage_of = list(case.cell_stage)
        count = dict(reconfigurations=0, moves=0, moves_worker=0, moves_robot=0, moves_cross_stage=0, unconfigured=0)
        transit, events = 0.0, 0
        for _ in range(options["event_limit"]):
            action = policy.act(env)
            # The same validation as in AssemblyEnv.step; it reads the simulator and does not change it.
            plan = validate_composite_action(env.sim, action)
            count["reconfigurations"] += int(plan.reconfigure)
            for change in (*plan.worker_changes, *plan.robot_changes):
                if change.target_cell is None:
                    count["unconfigured"] += 1
                elif change.is_relocation and change.relocation_time > 1e-12:
                    count["moves"] += 1
                    count[f"moves_{change.kind}"] += 1
                    count["moves_cross_stage"] += int(stage_of[change.source_physical_cell] != stage_of[change.target_cell])
                    transit += float(change.relocation_time)
            state, _, done, _ = env.step(action)
            events += 1
            if done:
                break
        else:
            raise ValueError("Event limit exceeded")
        env.sim.assert_consistent()
        orders = terminal(state, len(case.orders))
        if count["reconfigurations"] != env.sim.reconfiguration_count:
            raise ValueError("Reconfiguration count disagrees with the simulator")
        ops = list(env.sim.operations)
        modes = {m: [o for o in ops if o.mode is not None and o.mode.value == m] for m in ("H", "R", "HR")}
        if sum(map(len, modes.values())) != len(ops):
            raise ValueError("An operation has no execution mode")
        minutes = {m: sum(o.completion_time - o.start_time for o in v) for m, v in modes.items()}
        release = {o.order_id: o.release_time for o in state.orders}
        extra = probe(policy, events) if probe is not None else {}
        return dict(
            method=name, case=spec["instance_id"], run=desc["seed"], setting=spec["cell"], size=spec["size"],
            scenario=spec["parameters"]["scenario"], load=spec["parameters"]["load_ratio"],
            relocation=spec["parameters"]["relocation_multiplier"], mean_tardiness=repr(avg_tardiness(orders)),
            orders=len(orders), operations=len(ops), events=events, **count, transit_minutes=repr(transit),
            makespan=repr(max(o.completion_time for o in ops)), resources=len(env.sim.workers) + len(env.sim.robots),
            busy_minutes=repr(minutes["H"] + minutes["R"] + 2 * minutes["HR"]),
            ops_H=len(modes["H"]), ops_R=len(modes["R"]), ops_HR=len(modes["HR"]),
            minutes_H=repr(minutes["H"]), minutes_R=repr(minutes["R"]), minutes_HR=repr(minutes["HR"]),
            tardy_orders=sum(1 for o in orders if o[3] > 1e-9),
            flow_time=repr(sum(o[2] - release[o[0]] for o in orders) / len(orders)),
            max_tardiness=repr(max(o[3] for o in orders)), **extra)


def load() -> list[dict]:
    if not OUT.exists():
        return []
    with OUT.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(rows: list[dict], cases: list[dict]) -> None:
    order = {c["instance_id"]: i for i, c in enumerate(cases)}
    rows = sorted(rows, key=lambda r: (METHODS.index(r["method"]), order[r["case"]], int(r["run"])))
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(OUT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--methods", nargs="+", default=list(DEFAULT), choices=METHODS)
    ap.add_argument("--sizes", nargs="+", default=["S", "M", "L"], choices=["S", "M", "L"])
    ap.add_argument("--limit", type=int, default=0, help="first N cases of each size, for a trial run")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cases, descs, published = setup()
    chosen = []
    for size in args.sizes:  # short cases first
        of_size = [c for c in cases if c["size"] == size]
        chosen += of_size[:args.limit] if args.limit else of_size
    rows = load()
    done = {(r["method"], r["case"], r["run"]) for r in rows}
    tasks = [(m, d, c) for c in chosen for m in args.methods for d in descs[m]
             if (m, c["instance_id"], str(d["seed"])) not in done]
    print(f"{len(rows)} rows on file, {len(tasks)} episodes to run with {args.workers} workers", flush=True)
    start, last = time.time(), time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(episode, tasks, chunksize=1), 1):
            rows.append({k: str(v) for k, v in row.items()})
            if time.time() - last > 60 or i == len(tasks):
                save(fill(rows, published, descs), cases)
                last = time.time()
                print(f"  {i}/{len(tasks)} episodes, {(time.time() - start) / 60:.1f} min", flush=True)
    rows = fill(rows, published, descs)
    save(rows, cases)
    report(rows)


def fill(rows: list[dict], published: dict, descs: dict) -> list[dict]:
    """Attach the published value of each case and whether the re-simulation reproduces it."""
    by_case: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_case.setdefault((r["method"], r["case"]), []).append(r)
    for (method, case), group in by_case.items():
        ref = published.get((method, case))
        complete = len(group) == len(descs[method])
        mean = sum(float(r["mean_tardiness"]) for r in group) / len(group)
        for r in group:
            r["published"] = "" if ref is None else repr(ref)
            r["reproduced"] = "" if ref is None or not complete else str(int(abs(mean - ref) <= EPS))
    return rows


def report(rows: list[dict]) -> None:
    for method in METHODS:
        mine = [r for r in rows if r["method"] == method]
        if not mine:
            continue
        cases = {r["case"] for r in mine}
        checked = {r["case"] for r in mine if r["reproduced"] != ""}
        ok = {r["case"] for r in mine if r["reproduced"] == "1"}
        mean = sum(float(r["mean_tardiness"]) for r in mine) / len(mine)
        note = "reference, no published values" if method == "Fixed-ATC" else f"reproduced {len(ok)}/{len(checked)}"
        print(f"{method:13s} cases {len(cases):3d}  mean tardiness {mean:8.2f} min  {note}")


if __name__ == "__main__":
    main()
