"""Feasible online episodes, order-level results, caching, replay and causality checks.

A *case* is a registered instance specification (generator parameters and a
seed, or a CSV file with its hash). A *descriptor* names a solver:

    {"program": <program tree>}                       a scheduling program
    {"rule": <name>, "parameters": {...}, "seed": n}  a rule baseline

The objective of an episode is the arithmetic mean over orders of
max(0, completion - due) in minutes, with equal order weights.
"""

import hashlib
import math
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from filelock import FileLock

from rhca.config import options as default_options
from rhca.config import project
from rhca.problem.generator import InstanceGenerator
from rhca.problem.io import load_instance_csv
from rhca.sim.entities import OperationStatus
from rhca.sim.env import AssemblyEnv
from rhca.sim.state import CompositeAction, ResourceAssignment, ScheduleAssignment
from rhca.util import file_hash, json_digest, packed_read, packed_write, write_json

import json

OBJECTIVE = "case-mean-unweighted-tardiness-minutes-2"


def mean_tardiness(orders):
    """Mean tardiness in minutes; ``orders`` are rows [id, due, completion, tardiness]."""
    return math.fsum(row[3] for row in orders) / len(orders)


@lru_cache(maxsize=64)
def _instance(spec_json):
    spec = json.loads(spec_json)
    if "path" in spec:
        if file_hash(spec["path"]) != spec["file_sha256"]:
            raise ValueError("Instance file changed")
        case = load_instance_csv(spec["path"])
    else:
        case = InstanceGenerator(project()).sample(
            **spec["parameters"], seed=spec["seed"], instance_id=spec["instance_id"]
        )
    # The objective is unweighted: every order counts once.
    case = replace(case, orders=[replace(o, weight=1) for o in case.orders])
    if case.instance_id != spec["instance_id"]:
        raise ValueError("Case identity mismatch")
    return case, json_digest(asdict(case))


def instance(spec):
    """The instance of a case and the hash of its full content."""
    return _instance(json.dumps(spec, sort_keys=True))


def solver(desc, env):
    """Build and reset the policy named by a descriptor."""
    if set(desc) == {"program"}:
        from rhca.dsl.program import build

        policy = build(desc["program"], default_options())
    elif set(desc) == {"rule", "parameters", "seed"}:
        from rhca.baselines.policies import Policy

        policy = Policy(
            desc["rule"], {**default_options(), **desc["parameters"]}, desc["seed"]
        )
    else:
        raise ValueError("Unknown solver descriptor")
    policy.reset(env)
    return policy


def code(action):
    return [
        int(action.reconfigure),
        [[x.resource_id, x.target_cell] for x in action.worker_assignments],
        [[x.resource_id, x.target_cell] for x in action.robot_assignments],
        [[x.operation_id, x.cell_id] for x in action.schedule_assignments],
    ]


def decode(values):
    return CompositeAction(
        bool(values[0]),
        tuple(ResourceAssignment(*a) for a in values[1]),
        tuple(ResourceAssignment(*a) for a in values[2]),
        tuple(ScheduleAssignment(*a) for a in values[3]),
    )


def terminal(state, count):
    """Check completion, precedence and cell capacity; return the order-level results."""
    if len(state.orders) != count or any(
        not o.completed or o.completion_time is None for o in state.orders
    ):
        raise ValueError("Not all orders completed")
    routes, bookings = defaultdict(list), defaultdict(list)
    for op in state.operations:
        if (
            op.status is not OperationStatus.DONE
            or op.completion_time <= op.start_time
            or state.cells[op.assigned_cell].stage != op.stage
        ):
            raise ValueError("Incomplete or ineligible operation")
        routes[op.order_id].append((op.route_position, op.start_time, op.completion_time))
        bookings[op.assigned_cell].append((op.start_time, op.completion_time))
    for order in state.orders:
        end = order.release_time
        for _, start, finish in sorted(routes[order.order_id]):
            if start < end - 1e-6:
                raise ValueError("Release or precedence violation")
            end = finish
        if not routes[order.order_id] or abs(end - order.completion_time) > 1e-6:
            raise ValueError("Completion disagrees with final operation")
    for booked in bookings.values():
        booked.sort()
        if any(a[1] > b[0] + 1e-6 for a, b in zip(booked, booked[1:])):
            raise ValueError("Overlapping operations on one cell")
    return [
        [o.order_id, o.due_date, o.completion_time, max(0.0, o.completion_time - o.due_date)]
        for o in state.orders
    ]


def simulate(spec, desc, *, observer=None):
    """Run one episode and return (row, order results, encoded actions, log).

    For a program, ``log`` has one entry per decision event:
    [time, tardiness accrued until the next event, *observable features].
    The accrued values add up to the total tardiness of the episode, so they
    attribute the objective to the states in which it was incurred. For a rule
    baseline ``log`` is None. ``observer(env, policy, action)`` is called
    before every step.
    """
    case, fingerprint = instance(spec)
    limit = default_options()["event_limit"]
    env = AssemblyEnv(project())
    env.reset(case)
    policy = solver(desc, env)
    log = [] if "program" in desc else None
    times, actions = [], []
    trace = hashlib.sha256()
    total = 0.0
    for _ in range(limit):
        start = perf_counter()
        action = policy.act(env)
        times.append(1000 * (perf_counter() - start))
        now = env._last_state.time
        trace.update(repr((now, action)).encode())
        actions.append(code(action))
        if observer is not None:
            observer(env, policy, action)
        state, _, done, info = env.step(action)
        total += info["reward_twt"]
        if log is not None:
            log.append([now, -info["reward_twt"], *policy.values])
        if done:
            break
    else:
        raise ValueError("Event limit exceeded")
    env.sim.assert_consistent()
    orders = terminal(state, len(case.orders))
    z = mean_tardiness(orders)
    if not all(
        math.isclose(z * len(orders), v, abs_tol=1e-5, rel_tol=1e-10)
        for v in (-total, info["twt"])
    ):
        raise ValueError("Episode reward and order-level tardiness disagree")
    ordered = sorted(times)
    row = dict(
        case=case.instance_id,
        solver=json_digest(desc),
        z=z,
        tardy=sum(r[3] > 1e-9 for r in orders) / len(orders),
        orders=len(orders),
        events=len(actions),
        p95_ms=ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)],
        decision_ms=sum(times),
        trace=trace.hexdigest(),
        data_hash=fingerprint,
    )
    if log is not None:
        row.update(usage=policy.usage, reached=policy.reached, taken=policy.taken)
    return row, orders, actions, log


def witness_path(root, key, case_id):
    return Path(root) / "episodes" / key[:24] / (json_digest(case_id)[:24] + ".json.gz")


def run_episode(root, spec, desc, *, allow_invalid=False):
    """Simulate once per (case, solver) under ``root``; later calls read the stored witness.

    With ``allow_invalid`` a program that raises during simulation yields a row
    with an ``invalid`` field instead of an exception.
    """
    root = Path(root)
    key = json_digest(desc)
    cid = spec["instance_id"]
    path = witness_path(root, key, cid)
    identity = json_digest([spec, desc, OBJECTIVE])
    lock = root / "locks" / (json_digest([cid, key])[:3] + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock), timeout=86400):
        if path.exists():
            row = packed_read(path)["row"]
            if row["identity"] != identity:
                raise ValueError("Episode identity changed")
            return row
        try:
            row, orders, actions, log = simulate(spec, desc)
        except (ValueError, RuntimeError, ArithmeticError, AssertionError) as e:
            if not allow_invalid or "program" not in desc:
                raise
            row = dict(
                identity=identity,
                solver=key,
                case=cid,
                invalid=f"{type(e).__name__}: {e}"[:300],
            )
            packed_write(path, dict(row=row))
            return row
        row = dict(identity=identity, **row)
        packed_write(path, dict(row=row, orders=orders, actions=actions, log=log))
        return row


def episode_log(root, spec, desc):
    """The stored event log of a program episode (see ``simulate``)."""
    return packed_read(witness_path(root, json_digest(desc), spec["instance_id"]))["log"]


def replay(root, spec, desc):
    """Re-execute the stored actions on a fresh simulator and compare every result."""
    key = json_digest(desc)
    expected = packed_read(witness_path(root, key, spec["instance_id"]))
    case, fingerprint = instance(spec)
    env = AssemblyEnv(project())
    env.reset(case)
    trace = hashlib.sha256()
    for i, raw in enumerate(expected["actions"], 1):
        action = decode(raw)
        trace.update(repr((env._last_state.time, action)).encode())
        state, _, done, _ = env.step(action)
        if done != (i == len(expected["actions"])):
            raise ValueError("Incorrect replay length")
    env.sim.assert_consistent()
    orders = terminal(state, len(case.orders))
    row = expected["row"]
    if (
        orders != expected["orders"]
        or fingerprint != row["data_hash"]
        or trace.hexdigest() != row["trace"]
        or mean_tardiness(orders) != row["z"]
        or row["case"] != spec["instance_id"]
        or row["solver"] != key
    ):
        raise ValueError("Replayed schedule does not match its witness")
    return row


def prefix_equal(desc, spec):
    """Check that actions before a cutoff do not depend on orders released after it.

    The second copy of the case delays and alters every order released after
    the cutoff. Both runs must see equal states and take equal actions up to
    the cutoff. Returns the number of compared decisions.
    """
    case = instance(spec)[0]
    alt = deepcopy(case)
    arrivals = sorted({o.release_time for o in case.orders})
    if len(arrivals) < 2:
        raise ValueError("Need a nonempty future suffix")
    cutoff = arrivals[(len(arrivals) - 1) // 2]
    for order in alt.orders:
        if order.release_time > cutoff:
            order.release_time += 200.0
            order.due_date += 250.0
    last = max(alt.orders, key=lambda o: o.release_time)
    alt.orders.append(
        replace(
            last,
            order_id=max(o.order_id for o in alt.orders) + 1,
            release_time=last.release_time + 10,
            due_date=last.due_date + 10,
        )
    )
    envs = [AssemblyEnv(project()), AssemblyEnv(project())]
    policies = []
    for env, problem in zip(envs, (case, alt), strict=True):
        env.reset(problem)
        policies.append(solver(desc, env))
    count = 0
    while min(e._last_state.time for e in envs) <= cutoff:
        if envs[0]._last_state != envs[1]._last_state:
            raise ValueError("Observable prefixes diverged")
        acts = [p.act(e) for p, e in zip(policies, envs, strict=True)]
        if acts[0] != acts[1]:
            raise ValueError("Unreleased future orders changed an action")
        for e, a in zip(envs, acts, strict=True):
            e.step(a)
        count += 1
    return count
