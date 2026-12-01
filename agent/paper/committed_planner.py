"""First-observation policy inheritance and joint layout/dispatch scheduling."""

import math
from statistics import mean

from agent.baselines.rules import _schedule_options
from environment.state import ScheduleAssignment

from .evolution_policy import Program, ProgramPolicy
from .flow_clearance import PlantModel, joint_action
from .guarded_program import GuardPolicy, tree
from .visible_projection import anticipated_jobs

FEATURES = ("allowance", "initial_slowdown", "route_spread", "stages")
ORDERS = ("atc", "slack", "regret")


def first_observation(state, equipment):
    """Uses only the first released batch and the physical equipment catalog."""
    shop = PlantModel(equipment)
    workers, robots, _ = shop.current_layout(state)
    allowances, slowdowns, spreads = [], [], []
    for job in state.orders:
        p = job.product_type
        route = equipment.product_routes[p]
        best = sum(shop.minimum[p, s] for s in route)
        stages = []
        for s in route:
            times = [shop.duration(p, s, workers[c], robots[c]) for c in shop.cells[s]]
            stages.append(
                min((t for t in times if t is not None), default=4 * shop.minimum[p, s])
            )
        allowances.append((job.due_date - state.time) / best)
        slowdowns.append(sum(stages) / best)
        spreads.append(max(stages) / mean(stages))
    return {
        "allowance": mean(allowances),
        "initial_slowdown": mean(slowdowns),
        "route_spread": mean(spreads),
        "stages": len(shop.cells),
    }


def body_valid(body):
    if "commit" in body:
        if (
            set(body) != {"commit", "default"}
            or not isinstance(body["commit"], list)
            or not 1 <= len(body["commit"]) <= 3
        ):
            raise ValueError("Expected one to three commitment rules")
        for r in body["commit"]:
            if (
                set(r) != {"feature", "cut", "op", "use"}
                or r["feature"] not in FEATURES
                or r["op"] not in ("lt", "ge")
                or type(r["cut"]) not in (float, int)
                or not math.isfinite(r["cut"])
                or "commit" in r["use"]
            ):
                raise ValueError("Invalid observable commitment rule")
            body_valid(r["use"])
        if "commit" in body["default"]:
            raise ValueError("Expected a single default policy")
        body_valid(body["default"])
    elif "joint" in body:
        if set(body) != {"joint", "base"}:
            raise ValueError("Incomplete joint planner")
        Program(body["base"])
        q = body["joint"]
        if (
            not isinstance(q, dict)
            or set(q) != {"order", "reserve", "arrivals", "buffer", "flow"}
            or q["order"] not in ORDERS
            or type(q["reserve"]) is not bool
            or type(q["arrivals"]) is not int
            or q["arrivals"] not in (0, 1, 2)
            or q["buffer"] not in (0.0, 0.1, 0.25)
            or q["flow"] not in (0.02, 0.1)
        ):
            raise ValueError("Invalid joint scheduling recipe")
    else:
        tree(body)
    return body


def decide_leaf(body, features):
    for r in body.get("commit", ()):
        if (features[r["feature"]] < r["cut"]) == (r["op"] == "lt"):
            return r["use"]
    return body.get("default", body)


class CommittedPolicy:
    def __init__(self, body, options):
        self.body, self.options = body_valid(body), options

    def reset(self, env):
        obs = first_observation(env._last_state, env.sim.instance)
        self.policy = build_policy(decide_leaf(self.body, obs), self.options)
        self.policy.reset(env)

    def act(self, env):
        return self.policy.act(env)


def build_policy(body, options):
    if "commit" in body:
        return CommittedPolicy(body, options)
    if "joint" in body:
        return JointPolicy(body_valid(body), options)
    return (
        GuardPolicy(body, options) if "when" in body else ProgramPolicy(body, options)
    )


class JointPolicy(ProgramPolicy):
    """Score each feasible layout with a schedule and execute that schedule's first starts."""

    def __init__(self, body, options):
        super().__init__(body["base"], options)
        self.recipe = body["joint"]

    def act(self, env):
        self.plans = {}
        self.jobs = None
        return super().act(env)

    def visible_jobs(self, state):
        orders = {j.order_id: j for j in state.orders}
        ready, pending = {}, {}
        for op in state.operations:
            if op.status.value == "PROCESSING":
                ready[op.order_id] = state.cells[op.assigned_cell].busy_until
            elif op.status.value in ("READY", "BLOCKED"):
                pending.setdefault(op.order_id, []).append(op)
        jobs = []
        for oid, ops in pending.items():
            route, tail = [], 0.0
            for op in sorted(ops, key=lambda o: -o.route_position):
                route.append((op.operation_id, op.stage, tail))
                tail += self.shop.minimum[op.product_type, op.stage]
            jobs.append(
                (orders[oid], tuple(reversed(route)), ready.get(oid, state.time))
            )
        return jobs + list(anticipated_jobs(self.shop, state, self.recipe["arrivals"]))

    def plan(self, state, layout):
        key = tuple(map(tuple, layout))
        if key in self.plans:
            return self.plans[key]
        if self.jobs is None:
            self.jobs = self.visible_jobs(state)
        jobs = self.jobs
        workers, robots, available = layout
        free = available.copy()
        ready = [t for _, _, t in jobs]
        position = [0] * len(jobs)
        starts, tardy, flow = [], 0.0, 0.0
        now, h = state.time, self.shop.horizon
        reserve = self.recipe["reserve"]
        for _ in range(sum(len(route) for _, route, _ in jobs)):
            choices = []
            for j, (job, route, _) in enumerate(jobs):
                if position[j] == len(route):
                    continue
                oid, stage, tail = route[position[j]]
                cells = []
                for c in self.shop.cells[stage]:
                    p = self.shop.duration(
                        job.product_type, stage, workers[c], robots[c]
                    )
                    if p is not None:
                        t = max(ready[j], free[c])
                        cells.append((t + p, t, c, p))
                if not cells:
                    self.plans[key] = (1e9, 1e9, ())
                    return self.plans[key]
                if not reserve:
                    first = min(v[1] for v in cells)
                    cells = [v for v in cells if v[1] == first]
                cells.sort()
                finish, start, c, duration = cells[0]
                slack = job.due_date - finish - tail
                regret = cells[1][0] - finish if len(cells) > 1 else 0.0
                order = self.recipe["order"]
                if order == "slack":
                    priority = -slack / h
                else:
                    priority = -math.log(duration) - max(0.0, slack) / (
                        self.k * h / len(self.shop.cells)
                    )
                    if order == "regret":
                        priority += regret / h
                choices.append((start, -priority, job.due_date, oid, c, j, finish))
            start, _, _, oid, c, j, finish = min(choices)
            if start == now:
                starts.append(ScheduleAssignment(oid, c))
            ready[j] = free[c] = finish
            position[j] += 1
            job, route, _ = jobs[j]
            if position[j] == len(route):
                tardy += max(0.0, finish - job.due_date + self.recipe["buffer"] * h)
                flow += finish - now
        self.plans[key] = (tardy, flow, tuple(starts))
        return self.plans[key]

    def project(self, state, layouts, prefixes=None):
        values = [self.plan(state, x) for x in layouts]
        return [(tardy, self.recipe["flow"] * flow) for tardy, flow, _ in values]

    def starts(self, view, moves):
        state = view._last_state
        base = self.shop.current_layout(state)
        layout = self.shop.moved_layout(view, base, moves) if moves else base
        _, _, planned = self.plan(state, layout)
        proposal = joint_action(moves)
        prefix = ()
        for a in planned:
            legal = _schedule_options(
                view,
                reconfigure=proposal.reconfigure,
                workers=proposal.worker_assignments,
                robots=proposal.robot_assignments,
                prefix=prefix,
            )
            if any(candidate == a for candidate, _ in legal):
                prefix += (a,)
        if not prefix and not moves and not any(t > state.time for t in base[2]):
            # Deliberate waiting requires a known processing or relocation completion.
            from .policies import dispatch_atc_after

            return dispatch_atc_after(view, self.k, proposal)
        return joint_action(moves, prefix)
