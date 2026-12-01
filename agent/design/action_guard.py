"""Compare two legal complete actions using the same released-order continuation."""

from agent.baselines.rules import _schedule_options
from agent.paper.committed_planner import first_observation
from agent.paper.evolution_policy import Expression
from agent.paper.flow_clearance import joint_action
from agent.paper.flow_graph import FlowCandidates
from agent.paper.guarded_program import visible_features
from agent.paper.policies import BetaView, dispatch_atc_after
from environment.state import CompositeAction

WEIGHTS = {
    "flow_weight": (0, 0.02, 0.05, 0.1),
    "move_weight": (0, 0.05, 0.1, 0.2),
    "margin": (0, 0.005, 0.01, 0.02),
}


def settings(value):
    if not isinstance(value, dict) or value.keys() != WEIGHTS.keys():
        raise ValueError(
            "Specify flow_weight, move_weight and margin for forecast_guard"
        )
    if any(
        type(value[k]) not in (int, float) or value[k] not in vs
        for k, vs in WEIGHTS.items()
    ):
        raise ValueError("Unsupported action forecast weight")
    return {k: float(value[k]) for k in WEIGHTS}


def count_guards(body):
    if "refine_action" in body:
        return 1 + count_guards(body["anchor"])
    if "then" not in body:
        return 0
    return (
        int("forecast_guard" in body)
        + count_guards(body["then"])
        + count_guards(body["else"])
    )


def collect_counts(policy):
    rows = [policy.counts] if isinstance(policy, ActionGuard) else []
    for child in getattr(policy, "children", ()):
        rows.extend(collect_counts(child))
    return rows


class ActionGuard:
    def __init__(self, body, options):
        from .programs import OBS, build

        self.names = OBS
        self.weights = settings(body["forecast_guard"])
        self.condition = (
            Expression(body["state_condition"], OBS)
            if "state_condition" in body
            else None
        )
        self.children = [build(body["else"], options), build(body["then"], options)]
        self.k = options["atc_k"]

    def reset(self, env):
        for child in self.children:
            child.reset(env)
        self.shop = FlowCandidates(env.sim.instance)
        self.first = (
            first_observation(env._last_state, env.sim.instance)
            if self.condition
            else {}
        )
        self.counts = {
            "events": 0,
            "disagreements": 0,
            "forecasts": 0,
            "incomparable": 0,
            "selected": 0,
        }
        self.enabled = 0

    def layout(self, view, base, action):
        state = view._last_state
        moves, travel = [], 0.0
        for is_robot, assignments, resources in (
            (False, action.worker_assignments, state.workers),
            (True, action.robot_assignments, state.robots),
        ):
            for a in assignments:
                moves.append(
                    ("robot" if is_robot else "worker", a.resource_id, a.target_cell)
                )
                if a.target_cell >= 0:
                    origin = resources[a.resource_id].physical_cell
                    travel += self.shop.travel[is_robot][a.resource_id][origin][
                        a.target_cell
                    ]
        return (self.shop.moved_layout(view, base, moves) if moves else base), travel

    def act(self, env):
        self.counts["events"] += 1
        state = env._last_state
        parent = self.children[0].act(env)
        if self.condition:
            observed = {**self.first, **visible_features(state, self.shop.horizon)}
            if self.condition(*(observed[k] for k in self.names)) <= 0:
                return parent
        child = self.children[1].act(env)
        return self.better_action(BetaView(env), parent, child)

    def better_action(self, view, parent, child):
        if child == parent:
            return parent
        self.counts["disagreements"] += 1
        state = view._last_state
        # The common continuation fills available starts. Preserve intentional
        # idling by declining to compare any prefix that it could extend now.
        for a in (parent, child):
            if _schedule_options(
                view,
                reconfigure=a.reconfigure,
                workers=a.worker_assignments,
                robots=a.robot_assignments,
                prefix=a.schedule_assignments,
            ):
                self.counts["incomparable"] += 1
                return parent
        base = self.shop.current_layout(state)
        (left, travel_p), (right, travel_u) = [
            self.layout(view, base, a) for a in (parent, child)
        ]
        if left is None or right is None:
            raise ValueError("Illegal layout from action-forecast child")
        self.counts["forecasts"] += 1
        try:
            (zp, fp), (zu, fu) = self.shop.backlog_outcomes(
                state,
                [left, right],
                self.k,
                prefixes=[parent.schedule_assignments, child.schedule_assignments],
            )
        except ValueError as exc:
            if str(exc) != "Visible backlog cannot complete under a proposed layout":
                raise
            self.counts["incomparable"] += 1
            return parent
        jobs = max(1, sum(not j.completed for j in state.orders))
        resources = max(1, len(state.workers) + len(state.robots))
        h = self.shop.horizon
        gain = (zp - zu + self.weights["flow_weight"] * (fp - fu)) / (jobs * h)
        gain -= self.weights["move_weight"] * (travel_u - travel_p) / (resources * h)
        if gain <= self.weights["margin"]:
            return parent
        self.counts["selected"] += 1
        self.enabled += 1
        return child


def refinement_settings(recipe):
    if not isinstance(recipe, dict) or recipe.keys() != WEIGHTS.keys() | {"generators"}:
        raise ValueError("Expected generators and three action forecast weights")
    names = recipe["generators"]
    if (
        not isinstance(names, list)
        or not 1 <= len(names) <= 3
        or any(k not in ("keep", "urgent_move", "urgent_start") for k in names)
        or len(names) != len(set(names))
    ):
        raise ValueError("Specify one to three distinct action alternatives")
    return {"generators": names, **settings({k: recipe[k] for k in WEIGHTS})}


class ActionRefinement(ActionGuard):
    """Challenge an existing program's concrete action with one distinct legal neighbor."""

    def __init__(self, body, options):
        from .programs import build

        spec = refinement_settings(body["refine_action"])
        self.generators = spec["generators"]
        self.weights = {k: spec[k] for k in WEIGHTS}
        self.children = [build(body["anchor"], options)]
        self.condition = None
        self.k = options["atc_k"]

    def urgent_start(self, view, anchor):
        state = view._last_state
        orders = {j.order_id: j for j in state.orders}
        ready = {
            o.operation_id: o for o in state.operations if o.status.value == "READY"
        }
        tails = {
            k: sum(
                self.shop.minimum[o.product_type, s]
                for s in self.shop.routes[o.product_type][o.route_position + 1 :]
            )
            for k, o in ready.items()
        }
        prefix = ()
        while True:
            choices = _schedule_options(
                view,
                reconfigure=anchor.reconfigure,
                workers=anchor.worker_assignments,
                robots=anchor.robot_assignments,
                prefix=prefix,
            )
            if not prefix:
                choices = [
                    item
                    for item in choices
                    if item[0] not in anchor.schedule_assignments
                ]
                if not choices:
                    return anchor
            if not choices:
                break

            def rank(item):
                edge, p = item
                op = ready[edge.operation_id]
                return (
                    orders[op.order_id].due_date
                    - state.time
                    - p
                    - tails[edge.operation_id],
                    p,
                    edge.operation_id,
                    edge.cell_id,
                )

            prefix += (min(choices, key=rank)[0],)
        return CompositeAction(
            anchor.reconfigure,
            anchor.worker_assignments,
            anchor.robot_assignments,
            prefix,
        )

    def act(self, env):
        self.counts["events"] += 1
        parent = self.children[0].act(env)
        view, state = BetaView(env), env._last_state
        for name in self.generators:
            if name == "keep":
                if not (parent.worker_assignments or parent.robot_assignments):
                    continue
                proposal = dispatch_atc_after(view, self.k, CompositeAction.keep())
            elif name == "urgent_move":
                if not view.candidates().reconfigure_feasible:
                    continue
                moves, _ = self.shop.resource_action(
                    view,
                    self.shop.current_layout(state),
                    load=self.shop.urgent_work(state),
                )
                if not moves:
                    continue
                proposal = dispatch_atc_after(view, self.k, joint_action(moves[:1]))
            else:
                proposal = self.urgent_start(view, parent)
            if proposal != parent:
                return self.better_action(view, parent, proposal)
        return parent
