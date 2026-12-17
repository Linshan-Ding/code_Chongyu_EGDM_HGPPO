"""Run the paired study. Phase checkpoints use arm, program, source and full case hashes."""

import math
from concurrent.futures import as_completed
from pathlib import Path

from pce2.engine import require
from pce2.panels import ENDPOINTS, design_seed, mask
from pce_ablation.design import SELECTIONS, selected
from pce_ablation.policy import EDITS, VARIANTS, causal, settings, simulate
from pce_current.dataset import DATA, METHOD, OLD, PUBLIC, load, specs
from rhca.config import ROOT
from rhca.episode import replay, witness_path
from rhca.search.evaluation import orders_of
from rhca.util import (
    file_hash,
    immutable,
    json_digest,
    packed_read,
    packed_write,
    process_pool,
    usable_cpus,
)

TEST = ("formal", *OLD)
FIELDS = (
    "z",
    "tardy",
    "events",
    "trace",
    "moves",
    "pressure_events",
    "deferred",
    "replacements",
    "decision_ms",
    "p95_ms",
)


def source():
    paths = [
        "pce2/engine.py",
        "pce2/policy.py",
        "pce2/fairness.py",
        "pce_current/policy.py",
        "pce_ablation/policy.py",
        "pce_ablation/design.py",
        "pce2/search.py",
        "pce_ablation/runner.py",
    ]
    return json_digest({p: file_hash(ROOT / p) for p in paths})


def inputs():
    data = load()
    panels = specs()
    test = [c for p in TEST for c in panels[p]]
    require(
        len(test) == len({c["seed"] for c in test}) == 360,
        "Wrong case count or repeated seed",
    )
    plan = {
        "study": file_hash(PUBLIC / DATA),
        "replay_code": source(),
        "panels": {p: json_digest(panels[p]) for p in TEST},
        "reference": "A0",
        "random_search_sha256": file_hash(SELECTIONS),
        "variants": list(VARIANTS),
        "primary": list(ENDPOINTS),
        "analysis": "variant minus A0, two-sided sign flips by design, Holm across all contrasts",
    }
    return data, panels, plan


def original(data, index):
    block = data["panels"]["formal"]
    run = next(
        r for r in block["runs"] if r["method"] == METHOD and r["index"] == index
    )
    require(run["seed"] == design_seed("formal", "r2", index), "Wrong paired seed")
    return data["programs"][run["solver"]]["r2"], run["solver"]


def parameters(data, index, arm, parent):
    if arm == "A5":
        return selected(index, data["design_usage"]["formal"][index])
    return parent


def pilot(folder, data, panels, plan):
    """Check a small main case and replay the reference and all variants."""
    block = data["panels"]["formal"]
    j = mask(block["cases"], "main")[0]
    spec = panels["formal"][j]
    parent, solver = original(data, 0)
    results = {}
    for arm in EDITS:
        p = parameters(data, 0, arm, parent)
        desc = {"arm": arm, "program": settings(arm, p), "plan": json_digest(plan)}
        count = causal(arm, p, spec)
        run = simulate(arm, p, spec)
        run["row"]["solver"] = key = json_digest(desc)
        packed_write(witness_path(folder, key, spec["instance_id"]), run)
        row = replay(folder, spec, desc)
        if arm == "A0":
            saved = block["solvers"][solver]
            require(
                all(saved[k][j] == row[k] for k in ("trace", "z", "events")),
                "A0 mismatch",
            )
        results[arm] = {"events": row["events"], "prefix": count, "trace": row["trace"]}
    immutable(
        folder / "pilot.json",
        {"plan": plan, "case": spec["instance_id"], "verified": results},
    )
    print(
        "Pilot passed. A0 reproduced, all schedules replayed and future suffixes checked.",
        flush=True,
    )


def task(arm, parent, spec):
    row = simulate(arm, parent, spec)["row"]
    require(
        row["orders"] == orders_of(spec)
        and row["case"] == spec["instance_id"]
        and math.isfinite(row["z"])
        and row["z"] >= 0,
        "Invalid measurement",
    )
    return {k: row[k] for k in FIELDS}


def evaluate(pool, root, plan_id, cases, programs):
    """Record by position, never by display ID (two panels share display names)."""
    path = root / "test.json.gz"
    tag = json_digest([plan_id, programs, cases])
    rows = [[None] * len(cases) for _ in VARIANTS]
    if path.exists():
        checkpoint = packed_read(path)
        require(checkpoint["tag"] == tag, "Incompatible checkpoint")
        rows = checkpoint["rows"]
    pending = [
        (i, j) for i, row in enumerate(rows) for j, r in enumerate(row) if r is None
    ]
    pending.sort(key=lambda ij: -orders_of(cases[ij[1]]))
    work = {
        pool.submit(task, VARIANTS[i], programs[i], cases[j]): (i, j) for i, j in pending
    }
    for n, future in enumerate(as_completed(work), 1):
        i, j = work[future]
        rows[i][j] = future.result()
        if n % 250 == 0 or n == len(work):
            packed_write(path, {"tag": tag, "rows": rows})
            print(root.name, n, "/", len(work), flush=True)
    return rows


def run_index(root, index, pool, data, panels, plan):
    parent, solver = original(data, index)
    folder = root / f"run-{index:02d}"
    plan_id = json_digest(plan)

    cases = [c for name in TEST for c in panels[name]]
    programs = [parameters(data, index, arm, parent) for arm in VARIANTS]
    raw = evaluate(pool, folder, plan_id, cases, programs)
    scores = {}
    for arm, row in zip(VARIANTS, raw, strict=True):
        offset = 0
        scores[arm] = {}
        for name in TEST:
            end = offset + len(panels[name])
            scores[arm][name] = {k: [r[k] for r in row[offset:end]] for k in FIELDS}
            offset = end
        require(offset == len(row), "Incomplete evaluation")
    packed_write(
        root / f"trial-{index}.json.gz",
        {"plan": plan_id, "index": index, "a0": solver, "scores": scores},
    )
    print("Finished design", index, flush=True)


def run(root, indices, workers):
    root = Path(root)
    require(0 < workers <= usable_cpus(), "Worker count exceeds CPU allocation")
    data, panels, plan = inputs()
    pilot(root / "checks", data, panels, plan)
    if indices:
        with process_pool(workers) as pool:
            for i in indices:
                run_index(root, i, pool, data, panels, plan)
