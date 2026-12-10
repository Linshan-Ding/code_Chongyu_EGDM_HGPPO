"""Clairvoyant lower bounds on tiny cases from the offline MILP.

The offline model (rhca/baselines/optimization.py) knows all orders in
advance and omits rules of the simulator: the minimum time between two
reconfigurations and the coverage rule. Relocation times enter through their
shortest-path closure, because the simulator may reach a cell through
intermediate cells. The model is therefore a relaxation of the simulated
problem, and its dual bound is a lower bound on the total tardiness of every
online policy. Where the solver proves optimality, the bound is the optimum
of the relaxation.

The bounds serve two purposes: an independent check of the simulator (no
simulated schedule may beat a bound) and a reference for how far the online
methods are from a clairvoyant schedule on small cases.
"""

from dataclasses import replace

import numpy as np

from rhca.baselines.optimization import OfflineMILPReferenceSolver, OptimizationBaselineConfig
from rhca.config import CONFIGS
from rhca.episode import instance
from rhca.study.benchmark import design, panel
from rhca.util import json_digest, process_pool, read_json, write_json

PATH = CONFIGS / "tiny_bounds.json"


def closure(matrix):
    """Shortest relocation times between cells, per resource (Floyd-Warshall)."""
    d = np.array(matrix, dtype=float)
    for k in range(d.shape[1]):
        d = np.minimum(d, d[:, :, k:k + 1] + d[:, k:k + 1, :])
    return d.tolist()


def relaxed(case):
    return replace(case, worker_relocation_time=closure(case.worker_relocation_time),
                   robot_relocation_time=closure(case.robot_relocation_time))


def lower_bound(job):
    """Bound on the mean tardiness of one case (minutes) and how it was obtained."""
    spec, limit = job
    case, fingerprint = instance(spec)
    solver = OfflineMILPReferenceSolver(OptimizationBaselineConfig(offline_time_limit_seconds=limit))
    result = solver.solve(relaxed(case))
    orders = len(case.orders)
    bound = result.objective_twt if result.optimal else result.dual_bound
    return {
        "instance_id": spec["instance_id"],
        "data_sha256": fingerprint,
        "orders": orders,
        "operations": result.num_operations,
        # A bound can be slightly negative by solver tolerance; tardiness is never negative.
        "lower_bound": max(0.0, float(bound or 0.0)) / orders,
        "proven_optimal": bool(result.optimal),
        "incumbent": None if result.objective_twt is None else result.objective_twt / orders,
        "seconds": round(result.wall_time_seconds, 1),
    }


def compute(workers=1):
    """Solve every tiny case and store the bounds in configs/tiny_bounds.json."""
    limit = float(design()["tiny"]["time_limit_seconds"])
    cases = panel("tiny")
    with process_pool(workers) as pool:
        rows = list(pool.map(lower_bound, [(spec, limit) for spec in cases]))
    record = {"panel_sha256": json_digest(cases), "time_limit_seconds": limit, "cases": rows,
              "proven_optimal": sum(row["proven_optimal"] for row in rows)}
    write_json(PATH, record)
    return record


def bounds():
    """Stored bounds by case name; raises if they belong to another tiny panel."""
    record = read_json(PATH)
    if record["panel_sha256"] != json_digest(panel("tiny")):
        raise ValueError("configs/tiny_bounds.json belongs to another tiny panel: run `python -m rhca.cli bounds`")
    return {row["instance_id"]: row for row in record["cases"]}
