"""Feasible online episodes, order-level witnesses and independent physical replay."""

import gzip
import hashlib
import json
import math
import os
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from filelock import FileLock

from agent.design.programs import build
from agent.paper.config import project_config, settings
from agent.paper.flow_clearance import joint_action
from agent.paper.flow_graph import FlowCandidates, GraphFlowPolicy
from agent.paper.policies import BetaView, Policy, dispatch_atc_after
from agent.paper.storage import json_digest, read_json, write_json
from data.generator import InstanceGenerator
from data.io import load_instance_csv, save_instance_csv
from environment.env import AssemblyEnv
from environment.state import CompositeAction, ResourceAssignment, ScheduleAssignment

from .evidence import file_hash
from .protocol import RULES, avg_tardiness, immutable

descriptor_key = json_digest


def descriptor(program):
    return {"evolved": program, "unit": True, "seed": 0}


@lru_cache(maxsize=1)
def configuration():
    torch.set_num_threads(1)
    options = settings()
    cfg = project_config(options)
    # Online solvers use terminal unweighted tardiness; potential shaping is unused.
    cfg.env.reward.optional_potential_shaping = False
    return options, cfg


@lru_cache(maxsize=32)
def _instance(spec_json):
    spec = json.loads(spec_json)
    if "path" in spec:
        if file_hash(spec["path"]) != spec["file_sha256"]:
            raise ValueError("Single-instance CSV changed")
        case = load_instance_csv(spec["path"])
    else:
        _, cfg = configuration()
        case = InstanceGenerator(cfg).sample(
            **spec["parameters"], seed=spec["seed"], instance_id=spec["instance_id"]
        )
    case = replace(case, orders=[replace(o, weight=1) for o in case.orders])
    if case.instance_id != spec["instance_id"]:
        raise ValueError("Case identity mismatch")
    return case, json_digest(asdict(case))


def instance(spec):
    return _instance(json.dumps(spec, sort_keys=True))


def materialize(root, cases):
    for spec in cases:
        case, _ = instance(spec)
        path = root / "instances" / f"{spec['instance_id']}.csv"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(uuid.uuid4().hex + ".tmp")
            save_instance_csv(case, tmp)
            os.replace(tmp, path)


def packed_read(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def packed_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    try:
        with gzip.open(tmp, "wt", encoding="utf8", compresslevel=2) as f:
            json.dump(value, f, allow_nan=False, separators=(",", ":"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def witness_path(root, key, case):
    return Path(root) / "episodes" / key[:24] / (json_digest(case)[:24] + ".json.gz")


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


class Urgent:
    def __init__(self, options):
        self.options = options

    def reset(self, env):
        self.builder = FlowCandidates(env.sim.instance)

    def act(self, env):
        view = BetaView(env)
        state = view._last_state
        moves = ()
        if state.orders and view.candidates().reconfigure_feasible:
            moves, _ = self.builder.resource_action(
                view,
                self.builder.current_layout(state),
                load=self.builder.urgent_work(state),
            )
        return dispatch_atc_after(view, self.options["atc_k"], joint_action(moves))


class MinuteCandidates(FlowCandidates):
    def visible_costs(self, state, layouts, atc_k):
        terminal = [t for t, _ in self.backlog_outcomes(state, layouts, atc_k)]
        return torch.tensor(
            [(v - terminal[0]) / max(1, len(state.orders)) for v in terminal],
            dtype=torch.float32,
        )


class GraphPolicy(GraphFlowPolicy):
    def reset(self, env):
        self.builder = MinuteCandidates(env.sim.instance)
        self.opportunities = self.overrides = 0


def solver(root, desc, env):
    if desc.get("unit") is not True:
        raise ValueError("Formal solvers require equal order weights")
    options = {**configuration()[0], **desc.get("parameters", {})}
    if "evolved" in desc:
        policy = build(desc["evolved"], options)
    elif desc.get("method") == "Graph-Residual":
        path = (root / desc["checkpoint"]).resolve()
        if not path.is_relative_to(root.resolve()) or file_hash(path) != desc["sha256"]:
            raise ValueError("Graph checkpoint hash mismatch")
        policy = GraphPolicy.from_checkpoint(path, options, env.graph())
    elif desc.get("method") == "Urgent-ATC":
        policy = Urgent(options)
    elif desc.get("method") in RULES:
        policy = Policy(desc["method"], options, desc["seed"])
    else:
        raise ValueError("Unknown registered solver")
    policy.reset(env)
    return policy


def terminal(state, count):
    if len(state.orders) != count or any(
        not o.completed or o.completion_time is None for o in state.orders
    ):
        raise ValueError("Not all orders completed")
    routes, bookings = defaultdict(list), defaultdict(list)
    for op in state.operations:
        if (
            op.status.value != "DONE"
            or op.completion_time <= op.start_time
            or state.cells[op.assigned_cell].stage != op.stage
        ):
            raise ValueError("Incomplete or ineligible operation")
        routes[op.order_id].append(
            (op.route_position, op.start_time, op.completion_time)
        )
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
        [
            o.order_id,
            o.due_date,
            o.completion_time,
            max(0.0, o.completion_time - o.due_date),
        ]
        for o in state.orders
    ]


def run_episode(task):
    root, spec, desc, allow_invalid, *accounting = task
    key = descriptor_key(desc)
    cid = spec["instance_id"]
    path = witness_path(root, key, cid)
    identity = json_digest([spec, desc, "formal-unweighted-minutes-1"])
    lock = root / "locks" / (json_digest([cid, key])[:3] + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock), timeout=86400):
        if path.exists():
            row = packed_read(path)["row"]
            if row["identity"] != identity:
                raise ValueError("Episode identity changed")
            return row
        receipt = None
        if accounting:
            receipt = accounting[0] / (uuid.uuid4().hex + ".json")
            write_json(receipt, dict(identity=identity, status="started"))
        try:
            row = simulate(root, spec, desc, path, identity)
        except (ValueError, RuntimeError, ArithmeticError, AssertionError) as e:
            if not allow_invalid or "evolved" not in desc:
                raise
            failure = {
                "solver": key,
                "case": cid,
                "invalid": f"{type(e).__name__}: {e}",
            }
            packed_write(root / "rejections" / key[:16] / path.name, failure)
            row = failure
        if receipt:
            write_json(
                receipt,
                dict(
                    identity=identity,
                    status="invalid" if "invalid" in row else "complete",
                ),
            )
        return row


@torch.inference_mode()
def simulate(root, spec, desc, path, identity):
    case, fingerprint = instance(spec)
    options, cfg = configuration()
    env = AssemblyEnv(cfg)
    env.reset(case)
    policy = solver(root, desc, env)
    times, actions = [], []
    trace = hashlib.sha256()
    total = 0.0
    for _ in range(options["event_limit"]):
        start = perf_counter()
        action = policy.act(env)
        times.append(1000 * (perf_counter() - start))
        trace.update(repr((env._last_state.time, action)).encode())
        actions.append(code(action))
        state, _, done, info = env.step(action)
        total += info["reward_twt"]
        if done:
            break
    else:
        raise ValueError("Event limit exceeded")
    env.sim.assert_consistent()
    orders = terminal(state, len(case.orders))
    z = avg_tardiness(orders)
    if not all(
        math.isclose(z * len(orders), v, abs_tol=1e-5, rel_tol=1e-10)
        for v in (-total, info["twt"])
    ):
        raise ValueError("Episode reward and order-level tardiness disagree")
    row = dict(
        identity=identity,
        case=case.instance_id,
        solver=descriptor_key(desc),
        seed=desc["seed"],
        z=z,
        events=len(actions),
        p95_ms=float(np.percentile(times, 95)),
        decision_ms=sum(times),
        trace=trace.hexdigest(),
        data_hash=fingerprint,
    )
    packed_write(path, dict(row=row, orders=orders, actions=actions))
    return row


def measure(root, pool, descs, cases, *, candidates=False, accounting=None):
    unique = {descriptor_key(d): d for d in descs}
    protected = {s["split"] for s in cases if s.get("split") in ("blind", "transfer")}
    if protected:
        from .selection import deployed

        frozen = read_json(root / "freeze.json")
        reg = read_json(root / "registry.json")
        if frozen["registry"] != json_digest(reg):
            raise ValueError("Cannot evaluate a panel against another freeze")
        keys = set(frozen["methods"].values()) | set(frozen["runs"].values())
        allowed = {
            descriptor_key(d)
            for k in keys
            for d in deployed(frozen["catalog"][k], reg["online_seeds"])
        }
        registered = {
            json_digest(c) for split in protected for c in reg["panels"][split]
        }
        if not set(unique) <= allowed or any(
            json_digest(c) not in registered for c in cases
        ):
            raise ValueError("Unregistered test program or instance")
    for key, d in unique.items():
        immutable(root / "solvers" / (key + ".json"), d)
    extra = (accounting,) if accounting is not None else ()
    tasks = ((root, s, d, candidates, *extra) for d in unique.values() for s in cases)
    rows = {k: [] for k in unique}
    it = (
        map(run_episode, tasks)
        if pool is None
        else pool.map(run_episode, tasks, chunksize=1)
    )
    for row in it:
        rows[row["solver"]].append(row)
    return rows


def replay(task):
    root, spec, desc = task
    key = descriptor_key(desc)
    expected = packed_read(witness_path(root, key, spec["instance_id"]))
    case, fingerprint = instance(spec)
    env = AssemblyEnv(configuration()[1])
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
        or avg_tardiness(orders) != row["z"]
        or row["case"] != spec["instance_id"]
        or row["solver"] != key
    ):
        raise ValueError("Replayed schedule does not match its witness")
    return row


@torch.inference_mode()
def prefix_equal(root, desc, spec):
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
    envs = [AssemblyEnv(configuration()[1]), AssemblyEnv(configuration()[1])]
    policies = []
    for env, problem in zip(envs, (case, alt), strict=True):
        env.reset(problem)
        policies.append(solver(root, desc, env))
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
