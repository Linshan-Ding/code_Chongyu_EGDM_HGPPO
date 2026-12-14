"""R2 policy execution on the unmodified v2 simulator with compatible witnesses."""

import hashlib
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from filelock import FileLock

from pce2.policy import Responsive
from rhca.config import options, project
from rhca.episode import (
    OBJECTIVE,
    code,
    instance,
    mean_tardiness,
    terminal,
    witness_path,
)
from rhca.search.evaluation import orders_of
from rhca.sim.env import AssemblyEnv
from rhca.study import evaluation, exact, verify
from rhca.util import immutable, json_digest, packed_read, packed_write, process_pool


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(spec, parameters):
    case, fingerprint = instance(spec)
    env = AssemblyEnv(project())
    env.reset(case)
    policy = Responsive(parameters)
    policy.reset(env)
    trace = hashlib.sha256()
    actions, times = [], []
    total = 0.0
    for _ in range(options()["event_limit"]):
        begin = perf_counter()
        a = policy.act(env)
        times.append(1000 * (perf_counter() - begin))
        trace.update(repr((env._last_state.time, a)).encode())
        actions.append(code(a))
        state, _, done, info = env.step(a)
        total -= info["reward_twt"]
        if done:
            break
    else:
        raise ValueError("Event limit")
    env.sim.assert_consistent()
    orders = terminal(state, len(case.orders))
    z = mean_tardiness(orders)
    require(
        all(
            math.isclose(z * len(orders), v, abs_tol=1e-5, rel_tol=1e-10)
            for v in (total, info["twt"])
        ),
        "Different tardiness totals",
    )
    row = {
        "z": z,
        "case": spec["instance_id"],
        "orders": len(orders),
        "events": len(actions),
        "trace": trace.hexdigest(),
        "data_hash": fingerprint,
        "decision_ms": sum(times),
        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        "tardy": sum(o[3] > 1e-9 for o in orders) / len(orders),
        **{
            k: policy.counters[k]
            for k in ("moves", "deferred", "replacements", "pressure_events")
        },
    }
    return {"row": row, "actions": actions, "orders": orders}


def episode(job):
    root, spec, desc = job
    key = json_digest(desc)
    ident = json_digest([spec, desc, OBJECTIVE])
    path = witness_path(Path(root), key, spec["instance_id"])
    lock = Path(root) / "locks" / (ident[:3] + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock), timeout=3600):
        if path.is_file():
            item = packed_read(path)
        else:
            item = run(spec, desc["r2"])
            item["row"].update(identity=ident, solver=key)
            packed_write(path, item)
    require(item["row"]["identity"] == ident, "Wrong simulation in cache")
    return item["row"]


def causal(task):
    spec, desc = task
    original = instance(spec)[0]
    alternative = deepcopy(original)
    arrivals = sorted({o.release_time for o in original.orders})
    require(len(arrivals) > 1, "No future suffix")
    cut = arrivals[(len(arrivals) - 1) // 2]
    for order in alternative.orders:
        if order.release_time > cut:
            order.release_time += 200
            order.due_date += 250
    final = max(alternative.orders, key=lambda o: o.release_time)
    alternative.orders.append(
        replace(
            final,
            order_id=max(o.order_id for o in alternative.orders) + 1,
            release_time=final.release_time + 10,
            due_date=final.due_date + 10,
        )
    )
    environments = []
    for case in [original, alternative]:
        env = AssemblyEnv(project())
        env.reset(case)
        policy = Responsive(desc["r2"])
        policy.reset(env)
        environments.append((env, policy))
    count = 0
    while min(e._last_state.time for e, _ in environments) <= cut:
        require(
            environments[0][0]._last_state == environments[1][0]._last_state,
            "State divergence",
        )
        a, b = [policy.act(e) for e, policy in environments]
        require(a == b, "Actions depend on future orders")
        for e, _ in environments:
            e.step(a)
        count += 1
    return count


class Ledger:
    def __init__(self, root, limit, kernel, workers):
        self.root = str(root)
        self.limit = limit
        self.kernel = kernel
        self.spent = 0
        self.workers = workers
        self.known = {}
        self.registry = {}
        self.pool = None

    def key(self, p):
        desc = {"r2": p, "kernel": self.kernel}
        key = json_digest(desc)
        self.registry.setdefault(key, desc)
        return key

    def measure(self, ids, cases):
        todo = {}
        for pid in ids:
            for s in cases:
                key = (pid, s["instance_id"])
                if key not in self.known:
                    todo[key] = (self.root, s, self.registry[pid])
        jobs = sorted(todo.items(), key=lambda item: -orders_of(item[1][1]))
        charge = sum(orders_of(t[1]) for _, t in jobs)
        require(self.spent + charge <= self.limit, "Simulation budget")
        if jobs and self.workers > 1 and self.pool is None:
            self.pool = process_pool(self.workers)
        results = (self.pool.map if self.pool else map)(episode, [v for _, v in jobs])
        for (key, _), r in zip(jobs, results, strict=True):
            self.known[key] = r["z"]
        self.spent += charge

    def values(self, pid, cases):
        return [self.known[(pid, s["instance_id"])] for s in cases]

    def close(self):
        if self.pool:
            self.pool.shutdown()
            self.pool = None


def assess(home, folder, phase, panel, cases, descs, workers):
    root = home / "assessment"
    runs = []
    payload = [(str(root), case, desc) for desc in descs.values() for case in cases]
    payload.sort(key=lambda j: -orders_of(j[1]))
    if workers > 1:
        with process_pool(workers) as pool:
            records = list(pool.map(episode, payload, chunksize=1))
    else:
        records = list(map(episode, payload))
    lookup = {(row["solver"], row["case"]): row for row in records}
    jobs, prefixes = [], []
    bounds = exact.bounds() if panel == "tiny" else None
    for method, desc in descs.items():
        key = json_digest(desc)
        rows = [lookup[key, c["instance_id"]] for c in cases]
        require(
            all(math.isfinite(r["z"]) and r["z"] >= 0 for r in rows), "Failed episode"
        )
        if bounds:
            require(
                all(r["z"] >= bounds[r["case"]]["lower_bound"] - 1e-6 for r in rows),
                "Tiny lower bound",
            )
        runs.append(
            {
                "method": method,
                "solver": key,
                **{
                    k: [r[k] for r in rows]
                    for k in (
                        "z",
                        "events",
                        "orders",
                        "decision_ms",
                        "p95_ms",
                        "replacements",
                        "moves",
                        "deferred",
                        "tardy",
                        "pressure_events",
                    )
                },
            }
        )
        jobs.extend(
            (str(root), c, desc, r["z"]) for c, r in zip(cases, rows, strict=True)
        )
        if panel == phase:
            prefixes.extend((cases[i], desc) for i in (0, len(cases) // 2, -1))
    table = {
        "cases": [evaluation.case_info(c) for c in cases],
        "runs": runs,
        "panel": panel,
        "panel_sha256": json_digest(cases),
    }
    immutable(folder / (panel + ".json"), table)
    failures = [e for e in verify._map(verify._replay_episode, jobs, workers) if e]
    require(not failures, f"Replay error {failures[:2]}")
    checks = verify._map(causal, prefixes, workers) if prefixes else []
    require(all(v > 0 for v in checks), "Empty prefix")
    immutable(
        folder / (panel + "-verified.json"),
        {
            "sha256": json_digest(table),
            "schedules": len(jobs),
            "prefixes": len(checks),
            "errors": 0,
        },
    )
    print("assessment", panel, len(jobs), "verified", flush=True)
