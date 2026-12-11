"""Record v1 reference results with the v1 code (run at commit 1dde96e).

Usage (from the repository root at 1dde96e):
    python archive/v1/tools/make_golden.py OUTPUT.json [WORKERS]

The script simulates selected registered v1 test cases with the tuned v1 rules
and the nine archived PCE-study programs, checks every value against the
published v1 per-case tables, and stores scores, event counts, action-trace
hashes and order-level hashes.  The v2 test-suite replays the same cases with
the restructured code and requires identical results.
"""

import csv
import gzip
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

BLIND = {"S": (0, 9, 12, 21, 27, 30), "M": (7, 16, 25, 34), "L": (2, 23)}
RULES = {
    "Fixed-ATC": {"method": "Fixed-ATC", "unit": True, "parameters": {}, "seed": 0},
    "Periodic-ATC": {
        "method": "Periodic-ATC",
        "unit": True,
        "parameters": {"period_minutes": 20.0, "atc_k": 1.0},
        "seed": 0,
    },
    "Urgent-ATC": {
        "method": "Urgent-ATC",
        "unit": True,
        "parameters": {"atc_k": 1.0},
        "seed": 0,
    },
}
ALNS = {"alns_iterations": 20, "alns_moves": 2}
ONLINE = (457, 631, 829)
EXTRA = [  # generator branches that the v1 panels do not exercise
    ("S", "D2", 0.65, 0.5, "tight", 11),
    ("M", "D5", 0.95, 2.0, "loose", 12),
    ("L", "D2", 0.65, 2.0, "tight", 13),
    ("S", "D5", 0.95, 0.5, "medium", 14),
]
SIZES = {"S": (4, 7, 5, 4, 35, 3), "M": (6, 12, 8, 7, 80, 5), "L": (8, 18, 12, 10, 160, 8)}


def episode(task):
    from agent.formal import simulation as sim
    from agent.formal.protocol import avg_tardiness
    from agent.paper.storage import json_digest
    from agent.paper.policies import Policy
    from environment.env import AssemblyEnv

    spec, desc = task
    case, fingerprint = sim.instance(spec)
    options, cfg = sim.configuration()
    env = AssemblyEnv(cfg)
    env.reset(case)
    if desc.get("method") == "Fixed-ATC":
        policy = Policy("Fixed-ATC", {**options, **desc["parameters"]}, 0)
        policy.reset(env)
    else:
        policy = sim.solver(ROOT, desc, env)
    trace = hashlib.sha256()
    start = perf_counter()
    for count in range(1, options["event_limit"] + 1):
        action = policy.act(env)
        trace.update(repr((env._last_state.time, action)).encode())
        state, _, done, info = env.step(action)
        if done:
            break
    else:
        raise ValueError("Event limit exceeded")
    env.sim.assert_consistent()
    orders = sim.terminal(state, len(case.orders))
    return dict(
        case=case.instance_id,
        solver=json_digest(desc),
        z=avg_tardiness(orders),
        events=count,
        trace=trace.hexdigest(),
        orders=json_digest(orders),
        data_hash=fingerprint,
        seconds=round(perf_counter() - start, 3),
    )


def main(out, workers):
    from agent.formal import simulation as sim
    from agent.paper.storage import json_digest

    with gzip.open(ROOT / "reproducibility/formal-v4-registry.json.gz", "rt") as f:
        registry = json.load(f)
    blind = registry["panels"]["blind"]
    chosen = {size: [blind[i] for i in idx] for size, idx in BLIND.items()}
    freeze = json.loads((ROOT / "outputs/pce-ablation-v1/freeze.json").read_text())
    programs = {k: freeze["catalog"][v] for k, v in sorted(freeze["runs"].items())}
    deployed = set(freeze["methods"].values())

    tasks = []
    for size, cases in chosen.items():
        for spec in cases:
            tasks += [(spec, d) for d in RULES.values()]
            seeds = ONLINE if size != "L" else ONLINE[:1]
            tasks += [
                (spec, {"method": "RH-ALNS", "unit": True, "parameters": ALNS, "seed": s})
                for s in seeds
            ]
            for run, desc in programs.items():
                if size != "L" or (json_digest(desc) in deployed and spec is cases[0]):
                    tasks.append((spec, desc))
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(episode, tasks, chunksize=1))

    # Agreement with the published v1 tables.
    published = {}
    with (ROOT / "outputs/formal-v4/formal/blind/per-case.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            published[r["method"], r["case"]] = float(r["mean_tardiness"])
    with (ROOT / "outputs/pce-ablation-v1/blind/seed-cases.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            published[r["solver"], r["case"]] = float(r["mean_tardiness"])
    names = {json_digest(d): n for n, d in RULES.items()}
    checked, worst = 0, 0.0
    alns = {}
    for (spec, desc), row in zip(tasks, rows):
        if desc.get("method") == "RH-ALNS":
            alns.setdefault(row["case"], []).append(row["z"])
            continue
        key = (names.get(row["solver"], row["solver"]), row["case"])
        if key in published:
            checked += 1
            worst = max(worst, abs(published[key] - row["z"]))
    for case, values in alns.items():
        if len(values) == len(ONLINE):
            checked += 1
            worst = max(worst, abs(published["RH-ALNS", case] - sum(values) / len(values)))
    if worst > 1e-9:
        raise SystemExit(f"Published v1 scores are not reproduced (max gap {worst})")

    instances = []
    cfg = sim.configuration()[1]
    from data.generator import InstanceGenerator

    extra = []
    for size, scenario, load, reloc, due, seed in EXTRA:
        s, m, h, r, j, v = SIZES[size]
        extra.append(
            dict(
                instance_id=f"golden-{size}-{scenario}-{seed}",
                seed=seed,
                parameters=dict(
                    scale=size,
                    scenario=scenario,
                    load_ratio=load,
                    relocation_multiplier=reloc,
                    due_tightness=due,
                    worker_skill_density=0.75,
                    robot_capability_density=0.65,
                    instance_parameters=dict(S=s, M=m, H=h, R=r, J=j, V=v),
                ),
            )
        )
    for spec in [*blind[:36], *registry["panels"]["transfer"], *extra]:
        instances.append(dict(spec=spec, data_hash=sim.instance(spec)[1]))

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    value = dict(
        source_commit=commit,
        note="v1 reference results; regenerate only at source_commit",
        published_checks=dict(count=checked, max_abs_gap=worst),
        rules={n: d for n, d in RULES.items()},
        alns=dict(parameters=ALNS, online_seeds=list(ONLINE)),
        programs={run: desc for run, desc in programs.items()},
        deployed=sorted(deployed),
        instances=instances,
        episodes=[
            dict(spec=spec["instance_id"], descriptor=json_digest(desc), **row)
            for (spec, desc), row in zip(tasks, rows)
        ],
        descriptors={json_digest(d): d for _, d in tasks},
    )
    Path(out).write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False))
    print(len(rows), "episodes", checked, "published checks, max gap", worst)
    print("total seconds", round(sum(r["seconds"] for r in rows), 1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
