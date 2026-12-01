"""Compose whole programs while retaining the exact semantics of frozen ancestors."""

from copy import deepcopy
from statistics import mean

from agent.baselines.rules import _schedule_options
from agent.paper.committed_planner import FEATURES, JointPolicy, first_observation
from agent.paper.committed_planner import build_policy as historical_policy
from agent.paper.evolution_policy import Expression, Program
from agent.paper.flow_graph import FlowCandidates
from agent.paper.guarded_program import THRESHOLDS, visible_features
from agent.paper.policies import BetaView
from environment.state import CompositeAction, ScheduleAssignment

OBS = (*FEATURES, *THRESHOLDS)
EDGE = ("p", "wait", "finish", "gain", "regret", "tail", "slack", "relp", "queue")
CELL = ("p", "wait", "finish", "gain")


def formula(rule):
    if set(rule) != {"base", "edge", "cell", "arrivals", "buffer", "flow"}:
        raise ValueError(
            "A planner requires base, edge, cell, arrivals, buffer and flow"
        )
    if type(rule["arrivals"]) is not int or rule["arrivals"] not in (0, 1, 2):
        raise ValueError("arrivals must be 0, 1 or 2")
    for field in ("buffer", "flow"):
        if type(rule[field]) not in (int, float) or not 0 <= rule[field] <= 1:
            raise ValueError(f"{field} must be in [0,1]")
    base = Program(rule["base"]).data
    base.pop("projection", None)
    return {
        **rule,
        "base": base,
        "edge": Expression(rule["edge"], EDGE).source,
        "cell": Expression(rule["cell"], CELL).source,
    }


class GeneratedPlanner(JointPolicy):
    """Evaluate a layout and dispatch the feasible first starts of that same plan."""

    def __init__(self, rule, options):
        from agent.paper.evolution_policy import ProgramPolicy

        self.recipe = formula(rule)
        ProgramPolicy.__init__(self, self.recipe["base"], options)
        self.edge = Expression(rule["edge"], EDGE)
        self.cell = Expression(rule["cell"], CELL)

    def plan(self, state, layout):
        key = tuple(map(tuple, layout))
        if key in self.plans:
            return self.plans[key]
        if self.jobs is None:
            self.jobs = self.visible_jobs(state)
        jobs = self.jobs
        workers, robots, available = layout
        free = list(available)
        ready = [t for _, _, t in jobs]
        position = [0] * len(jobs)
        now, h = state.time, self.shop.horizon
        queue = sum(o.status.value == "READY" for o in state.operations) / len(
            state.cells
        )
        starts, tardy, flow = [], 0.0, 0.0
        for _ in range(sum(len(route) for _, route, _ in jobs)):
            choices = []
            for j, (order, route, _) in enumerate(jobs):
                if position[j] == len(route):
                    continue
                oid, stage, tail = route[position[j]]
                cells = []
                for c in self.shop.cells[stage]:
                    duration = self.shop.duration(
                        order.product_type, stage, workers[c], robots[c]
                    )
                    if duration is not None:
                        start = max(ready[j], free[c])
                        cells.append((start, duration, c))
                if not cells:
                    self.plans[key] = (1e9, 1e9, ())
                    return self.plans[key]
                first = min(t for t, _, _ in cells)
                immediate = min(t + p for t, p, _ in cells if t == first)

                def cell_rank(item, ready_at=ready[j], immediate_finish=immediate):
                    t, p, c = item
                    return (
                        self.cell(
                            p / h,
                            (t - ready_at) / h,
                            (t + p - now) / h,
                            (immediate_finish - t - p) / h,
                        ),
                        t + p,
                        t,
                        c,
                    )

                start, p, c = min(cells, key=cell_rank)
                finish = start + p
                regret = min(
                    (t + d - finish for t, d, k in cells if k != c), default=0.0
                )
                avg = mean(d for _, d, _ in cells)
                slack = order.due_date - finish - tail
                priority = self.priority(
                    order.weight, p, avg, tail, order.due_date, start
                )
                priority += self.edge(
                    p / h,
                    (start - ready[j]) / h,
                    (finish - now) / h,
                    (immediate - finish) / h,
                    regret / h,
                    tail / h,
                    slack / h,
                    p / avg,
                    queue,
                )
                choices.append((start, -priority, order.due_date, oid, c, j, finish))
            start, _, _, oid, c, j, finish = min(choices)
            if start == now:
                starts.append(ScheduleAssignment(oid, c))
            ready[j] = free[c] = finish
            position[j] += 1
            if position[j] == len(jobs[j][1]):
                tardy += max(
                    0.0, finish - jobs[j][0].due_date + self.recipe["buffer"] * h
                )
                flow += finish - now
        self.plans[key] = (tardy, flow, tuple(starts))
        return self.plans[key]


class EdgeDispatcher:
    """A shared migration donor plus an evolved priority on feasible operation-cell edges."""

    def __init__(self, body, options):
        self.donor = build(body["moves"], options)
        self.edge = Expression(body["priority"], EDGE)

    def reset(self, env):
        self.donor.reset(env)
        self.shop = FlowCandidates(env.sim.instance)

    def act(self, env):
        a = self.donor.act(env)
        view, state = BetaView(env), env._last_state
        jobs = {j.order_id: j for j in state.orders}
        ops = {o.operation_id: o for o in state.operations if o.status.value == "READY"}
        starts = ()
        h = self.shop.horizon
        while True:
            choices = _schedule_options(
                view,
                reconfigure=a.reconfigure,
                workers=a.worker_assignments,
                robots=a.robot_assignments,
                prefix=starts,
            )
            if not choices:
                return CompositeAction(
                    a.reconfigure, a.worker_assignments, a.robot_assignments, starts
                )
            avg = mean(p for _, p in choices)

            def rank(item, edges=choices, mean_duration=avg):
                edge, p = item
                op = ops[edge.operation_id]
                job = jobs[op.order_id]
                tail = sum(
                    self.shop.minimum[op.product_type, s]
                    for s in self.shop.routes[op.product_type][op.route_position + 1 :]
                )
                alternatives = [
                    d
                    for e, d in edges
                    if e.operation_id == edge.operation_id and e != edge
                ]
                slack = (job.due_date - state.time - p - tail) / h
                priority = self.edge(
                    p / h,
                    0,
                    p / h,
                    (min([p, *alternatives]) - p) / h,
                    (min(alternatives, default=p) - p) / h,
                    tail / h,
                    slack,
                    p / mean_duration,
                    len(ops) / len(state.cells),
                )
                return priority, -job.due_date, -op.operation_id, -edge.cell_id

            starts += (max(choices, key=rank)[0],)


class Branch:
    def __init__(self, body, options):
        self.body = body
        self.initial = "commit" in body
        if self.initial:
            self.children = [build(r["use"], options) for r in body["commit"]] + [
                build(body["default"], options)
            ]
        else:
            self.children = [build(body["then"], options), build(body["else"], options)]
            self.expr = Expression(body["switch"], OBS) if "switch" in body else None

    def reset(self, env):
        self.first = first_observation(env._last_state, env.sim.instance)
        self.horizon = FlowCandidates(env.sim.instance).horizon
        self.active = 0
        if self.initial:
            for index, r in enumerate(self.body["commit"]):
                if (self.first[r["feature"]] < r["cut"]) == (r["op"] == "lt"):
                    self.active = index
                    break
            else:
                self.active = len(self.children) - 1
        for policy in self.children:
            policy.reset(env)
        self.enabled = 0

    def act(self, env):
        if not self.initial:
            features = {**self.first, **visible_features(env._last_state, self.horizon)}
            if self.expr is not None:
                on = self.expr(*(features[n] for n in OBS)) > 0
            else:
                r = self.body["when"]
                on = (features[r["feature"]] >= r["threshold"]) == (r["op"] == "ge")
            self.active = 0 if on else 1
        self.enabled += self.active == 0
        return self.children[self.active].act(env)


def build(body, options):
    if "refine_action" in body:
        from .action_guard import ActionRefinement

        return ActionRefinement(body, options)
    if "forecast_guard" in body:
        from .action_guard import ActionGuard

        return ActionGuard(body, options)
    if "route_when" in body:
        from .calendar_planner import WholeProgramRouter

        return WholeProgramRouter(body, options)
    if "calendar" in body:
        from .calendar_planner import CalendarPlanner

        return CalendarPlanner(body, options)
    if "switch" in body or "when" in body or "commit" in body:
        return Branch(body, options)
    if "planner" in body:
        return GeneratedPlanner(body["planner"], options)
    if "moves" in body:
        return EdgeDispatcher(body, options)
    return historical_policy(body, options)


def sites(body, path=()):
    if "refine_action" in body:
        yield from sites(body["anchor"], (*path, "anchor"))
    elif "then" in body:
        for key in ("then", "else"):
            yield from sites(body[key], (*path, key))
    elif "commit" in body:
        for i, guard in enumerate(body["commit"]):
            yield from sites(guard["use"], (*path, "commit", i, "use"))
        yield from sites(body["default"], (*path, "default"))
    else:
        yield path, body


def compile_edit(parent, proposal, *, fixed_moves=None):
    idea = proposal["idea"]
    if not isinstance(idea, str) or not 1 <= len(idea.strip()) <= 1000:
        raise ValueError("Expected a short design idea")
    test = Expression(proposal["condition"], OBS).source
    if fixed_moves is not None:
        edge = Expression(proposal["priority"], EDGE).source
        child = {"moves": fixed_moves, "priority": edge}
    else:
        leaf = {"planner": formula(proposal["rule"])}
        target = proposal["target"]
        paths = list(sites(parent))
        if type(target) is not int or not -1 <= target < len(paths):
            raise ValueError("Invalid parent leaf index")
        path = () if target == -1 else paths[target][0]
        child = leaf
        if path:
            child = deepcopy(parent)
            node = child
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = leaf
    if child == parent:
        raise ValueError("Unchanged candidate")
    return child, {"switch": test, "then": child, "else": parent}
