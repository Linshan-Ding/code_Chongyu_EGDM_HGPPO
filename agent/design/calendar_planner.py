"""Gap-insertion schedules for released jobs under alternative resource layouts."""

from bisect import insort
from statistics import mean

from agent.paper.committed_planner import JointPolicy
from agent.paper.evolution_policy import Expression, ProgramPolicy
from agent.paper.guarded_program import visible_features
from environment.state import ScheduleAssignment

ORDER = ("due", "work", "slack", "ready", "ops")


class WholeProgramRouter:
    """Select a complete donor or recipient from observable capacity and backlog."""

    def __init__(self, body, options):
        from .programs import OBS, build

        self.names = (*OBS, "travel_scale", "busy_share")
        self.condition = Expression(body["route_when"], self.names)
        self.children = [build(body[name], options) for name in ("then", "else")]

    def reset(self, env):
        from agent.paper.committed_planner import first_observation
        from agent.paper.flow_graph import FlowCandidates

        eq = env.sim.instance
        self.horizon = FlowCandidates(eq).horizon
        self.first = first_observation(env._last_state, eq)
        travel = [
            value
            for tensor in (eq.worker_relocation_time, eq.robot_relocation_time)
            for matrix in tensor
            for row in matrix
            for value in row
            if value > 0
        ]
        self.first["travel_scale"] = (
            (mean(travel) if travel else 0.0) * eq.num_stages / self.horizon
        )
        self.enabled = 0
        for child in self.children:
            child.reset(env)

    def act(self, env):
        state = env._last_state
        features = {**self.first, **visible_features(state, self.horizon)}
        features["busy_share"] = mean(
            (cell.busy_until or state.time) > state.time for cell in state.cells
        )
        use_donor = self.condition(*(features[n] for n in self.names)) > 0
        self.enabled += use_donor
        return self.children[0 if use_donor else 1].act(env)


class CalendarPlanner(JointPolicy):
    """Book a complete route for each job, filling unused gaps in each cell calendar."""

    def __init__(self, body, options):
        self.recipe = body["calendar"]
        self.job_key = Expression(self.recipe["order"], ORDER)
        ProgramPolicy.__init__(self, body["base"], options)

    def plan(self, state, layout):
        key = tuple(map(tuple, layout))
        if key in self.plans:
            return self.plans[key]
        if self.jobs is None:
            self.jobs = self.visible_jobs(state)
        now, h = state.time, self.shop.horizon
        workers, robots, available = layout
        features = []
        routes = []
        for job, route, release in self.jobs:
            steps = []
            for op, stage, _ in route:
                cells = [
                    (c, p)
                    for c in self.shop.cells[stage]
                    if (
                        p := self.shop.duration(
                            job.product_type, stage, workers[c], robots[c]
                        )
                    )
                    is not None
                ]
                if not cells:
                    self.plans[key] = (1e10, 1e10, ())
                    return self.plans[key]
                steps.append((op, cells))
            work = sum(min(p for _, p in cells) for _, cells in steps) / h
            due = (job.due_date - now) / h
            ready = (release - now) / h
            features.append((due, work, due - ready - work, ready, len(route)))
            routes.append(steps)

        def construct(sequence):
            calendars = [[] for _ in available]
            starts = []
            tardy = flow = 0.0
            for j in sequence:
                job, _, t = self.jobs[j]
                for op, cells in routes[j]:
                    best = None
                    for cell, p in cells:
                        at = max(available[cell], t)
                        for left, right in calendars[cell]:
                            if at + p <= left:
                                break
                            at = max(at, right)
                        rank = (
                            at + p + self.recipe["wait"] * (at - t),
                            at + p,
                            at,
                            cell,
                        )
                        if best is None or rank < best:
                            best = rank
                    _, finish, start, cell = best
                    insort(calendars[cell], (start, finish))
                    if start == now:
                        starts.append(ScheduleAssignment(op, cell))
                    t = finish
                tardy += max(0.0, t - job.due_date + self.recipe["buffer"] * h)
                flow += t - now
            return tardy, self.recipe["flow"] * flow, tuple(starts)

        keys = [
            self.job_key,
            lambda due, work, slack, ready, ops: due,
            lambda due, work, slack, ready, ops: ready + work,
        ]
        sequences = {
            tuple(sorted(range(len(routes)), key=lambda j: (fn(*features[j]), j))): None
            for fn in keys[: self.recipe["ensemble"]]
        }
        best_key, best_result, best_seq = (float("inf"), float("inf")), None, ()
        for sequence in sequences:
            result = construct(sequence)
            score = (sum(result[:2]), result[0])
            if score < best_key:
                best_key, best_result, best_seq = score, result, sequence
        # Adjacent exchanges near the front alter the very next executable starts.
        for pos in range(min(self.recipe["swaps"], len(best_seq) - 1)):
            alt = list(best_seq)
            alt[pos], alt[pos + 1] = alt[pos + 1], alt[pos]
            result = construct(alt)
            score = (sum(result[:2]), result[0])
            if score < best_key:
                best_key, best_result, best_seq = score, result, alt
        self.plans[key] = best_result
        return best_result

    def project(self, state, layouts, prefixes=None):
        return [self.plan(state, layout)[:2] for layout in layouts]
