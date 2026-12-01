"""Typed, bounded programs for event-driven resource migration and dispatch."""
import ast
import hashlib
import json
import math
import operator
from itertools import combinations

from agent.baselines.rules import _schedule_options
from environment.state import CompositeAction
from .flow_clearance import joint_action
from .flow_graph import FlowCandidates
from .policies import BetaView, dispatch_atc_after
from .visible_projection import DEFAULT as PROJECTION_DEFAULT, anticipated_jobs, projection_settings

GATE = ("n", "q", "late", "transit")
LAYOUT = ("z", "flow", "clear", "bottle", "travel", "moves", "keep", "n", "late")
DISPATCH = ("atc", "wspt", "weight", "p", "tail", "slack", "relp")
FORECASTS = ("forecast", "short_forecast", "long_forecast", "weighted_forecast")
GENERATORS = (*FORECASTS, "visible", "urgent", "neighbors")
SEED = dict(generators=["forecast", "visible", "urgent"], width=0, pairs=False,
            gate="1", layout="z", margin=0.05, dispatch="atc")
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: lambda a, b: a / (b if abs(b) >= 1e-6 else math.copysign(1e-6, b))}
FUNCTIONS = {"min": (2, min), "max": (2, max), "abs": (1, abs),
             "log1p": (1, lambda x: math.log1p(max(0., x)))}


class Expression:
    """Compile the numeric grammar to closures. Generated text is never run as Python."""
    def __init__(self, source, names):
        if not isinstance(source, str) or len(source) > 300:
            raise ValueError("expression must be a string of at most 300 characters")
        try:
            root = ast.parse(source.strip(), mode="eval").body
        except (SyntaxError, RecursionError) as exc:
            raise ValueError("invalid expression syntax") from exc
        if sum(1 for _ in ast.walk(root)) > 85:
            raise ValueError("expression exceeds node budget")
        def build(node, depth):
            if depth > 12:
                raise ValueError("expression exceeds nesting budget")
            if isinstance(node, ast.Name) and node.id in names:
                index = names.index(node.id)
                return lambda v: v[index]
            if isinstance(node, ast.Constant) and type(node.value) in (float, int) and abs(node.value) <= 100:
                value = float(node.value)
                return lambda v: value
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                operand = build(node.operand, depth + 1)
                return operand if isinstance(node.op, ast.UAdd) else lambda v: -operand(v)
            if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
                op = BINARY[type(node.op)]
                left, right = build(node.left, depth + 1), build(node.right, depth + 1)
                return lambda v: op(left(v), right(v))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS:
                arity, fun = FUNCTIONS[node.func.id]
                if not node.keywords and len(node.args) == arity:
                    a = build(node.args[0], depth + 1)
                    if arity == 1:
                        return lambda v: fun(a(v))
                    b = build(node.args[1], depth + 1)
                    return lambda v: fun(a(v), b(v))
            raise ValueError(f"unknown numeric expression or variable: {ast.unparse(node)[:50]}")
        self.fn = build(root, 0)
        self.source = ast.unparse(root)

    def __call__(self, *values):
        result = self.fn(values)
        if not math.isfinite(result):
            raise ValueError("nonfinite program score")
        return result


class Program:
    def __init__(self, value):
        if not isinstance(value, dict) or set(value) - {"projection"} != set(SEED):
            raise ValueError("expected complete program fields: " + ", ".join(SEED))
        gens = value["generators"]
        if (not isinstance(gens, list) or not 1 <= len(gens) <= len(GENERATORS)
                or any(g not in GENERATORS for g in gens) or len(set(gens)) != len(gens)):
            raise ValueError("generators must be distinct and chosen from " + ", ".join(GENERATORS))
        width, pairs, margin = value["width"], value["pairs"], value["margin"]
        if type(width) is not int or not 0 <= width <= 8 or type(pairs) is not bool:
            raise ValueError("width must be integer 0..8 and pairs boolean")
        if (("neighbors" in gens) != (width > 0)) or (pairs and width < 2):
            raise ValueError("neighbors requires positive width and pairs requires width >= 2")
        if type(margin) not in (int, float) or not 0 <= margin <= 1:
            raise ValueError("margin must be a number in [0, 1]")
        self.gate = Expression(value["gate"], GATE)
        self.layout = Expression(value["layout"], LAYOUT)
        self.dispatch = Expression(value["dispatch"], DISPATCH)
        self.data = dict(generators=list(gens), width=width, pairs=pairs, margin=float(margin),
                         gate=self.gate.source, layout=self.layout.source, dispatch=self.dispatch.source)
        projection = projection_settings(value.get("projection", {}))
        if projection != PROJECTION_DEFAULT:
            self.data["projection"] = projection
        self.id = hashlib.sha256(json.dumps(self.data, sort_keys=True).encode()).hexdigest()
        for expr, fields in ((self.gate,GATE), (self.layout,LAYOUT), (self.dispatch,DISPATCH)):
            for v in (0., -1., 1., 50.):
                expr(*([v] * len(fields)))


class ProgramPolicy:
    def __init__(self, program, options):
        self.program = program if isinstance(program, Program) else Program(program)
        self.options = options

    def reset(self, env):
        self.shop = FlowCandidates(env.sim.instance)
        self.native_atc = self.program.data["dispatch"] == "atc"
        self.k = self.options["atc_k"]
        self.projection = self.program.data.get("projection", PROJECTION_DEFAULT)

    def priority(self, weight, duration, mean_p, tail, due, now):
        slack = due - now - duration - tail
        wspt = math.log(weight / duration)
        atc = wspt - max(0., slack) / (self.k * mean_p)
        h = self.shop.horizon
        return self.program.dispatch(atc, wspt, weight, duration/h, tail/h, slack/h, duration/mean_p)

    def starts(self, view, moves):
        proposal = joint_action(moves)
        trial_width = self.projection["starts"]
        if self.native_atc and not trial_width:
            return dispatch_atc_after(view, self.k, proposal)
        state = view._last_state
        orders = {o.order_id:o for o in state.orders}
        operations = {o.operation_id:o for o in state.operations if o.status.value == "READY"}
        tails = {key:sum(self.shop.minimum[op.product_type,s] for s in
                         self.shop.routes[op.product_type][op.route_position+1:]) for key,op in operations.items()}
        prefix = ()
        layout = None
        while True:
            choices = _schedule_options(view, reconfigure=proposal.reconfigure, workers=proposal.worker_assignments,
                                        robots=proposal.robot_assignments, prefix=prefix)
            if not choices:
                return joint_action(moves, prefix)
            avg = sum(p for _,p in choices) / len(choices)
            def rank(item):
                a, p = item
                o = orders[operations[a.operation_id].order_id]
                return (self.priority(o.weight, p, avg, tails[a.operation_id], o.due_date, state.time),
                        -o.due_date, -a.operation_id, -a.cell_id)
            preferred = max(choices, key=rank)[0]
            if trial_width and len(choices) > 1:
                if layout is None:
                    base = self.shop.current_layout(state)
                    layout = self.shop.moved_layout(view, base, moves) if moves else base
                trials = [a for a, _ in sorted(choices, key=rank, reverse=True)[:trial_width]]
                costs = self.project(state, [layout] * len(trials), [prefix + (a,) for a in trials])
                # A small flow-time coefficient breaks near-ties on loose due dates.
                preferred = trials[min(range(len(trials)), key=lambda i: costs[i][0] + .05 * costs[i][1])]
            prefix += (preferred,)

    def project(self, state, layouts, prefixes=None):
        return self.shop.backlog_outcomes(
            state, layouts, self.k, None if self.native_atc else self.priority,
            prefixes=prefixes, forecast_jobs=anticipated_jobs(self.shop, state, self.projection["arrivals"]),
            due_buffer=self.projection["buffer"] * self.shop.horizon,
        )

    def neighbors(self, view, base, loads):
        spec, shop, state = self.program.data, self.shop, view._last_state
        masks = view.candidates()
        legal = []
        for kind, groups, resources in (("worker",masks.worker,state.workers), ("robot",masks.robot,state.robots)):
            for group in groups:
                rid = group.resource_id
                for target in group.target_cells:
                    if target == resources[rid].configured_cell:
                        continue
                    move = (kind, rid, target)
                    layout = shop.moved_layout(view, base, (move,))
                    if layout is not None:
                        legal.append(((move,), layout))
        # Interleave forecast and due-date-sensitive rankings; neither needs future arrivals.
        def shortlist(plans, size):
            rankings = [sorted(plans, key=lambda entry: shop.clearance_cost(entry[1], load, state.time))
                        for load in (loads["forecast"],loads["urgent"])]
            found = {}
            for same_rank in zip(*rankings):
                for moves, layout in same_rank:
                    found.setdefault(tuple(sorted(moves)), (moves, layout))
                    if len(found) == size:
                        return list(found.values())
            return list(found.values())
        singles = shortlist(legal, spec["width"])
        if not spec["pairs"]:
            return singles
        doubles = []
        for ((a,),_), ((b,),_) in combinations(singles[:4], 2):
            if a[:2] == b[:2]:
                continue
            layout = shop.moved_layout(view, base, (a,b))
            if layout is not None:
                doubles.append(((a,b), layout))
        return singles + shortlist(doubles, min(3, spec["width"]))

    def act(self, env):
        view = BetaView(env)
        state, shop, spec = view._last_state, self.shop, self.program.data
        if not state.orders or not view.candidates().reconfigure_feasible:
            return self.starts(view, ())
        active = [j for j in state.orders if not j.completed]
        n = len(active)
        late = sum(j.due_date < state.time for j in active) / max(1, n)
        q = len(state.ready_operation_ids) / len(state.cells)
        transit = sum(r.relocation_target is not None for group in (state.workers,state.robots) for r in group)
        if self.program.gate(n, q, late, transit / (len(state.workers)+len(state.robots))) <= 0:
            return self.starts(view, ())
        base = shop.current_layout(state)
        loads = {"forecast": shop.workload(state), "visible": shop.workload(state, arrival_horizons=0.),
                 "urgent": shop.urgent_work(state)}
        for name, horizon in (("short_forecast", 0.25), ("long_forecast", 2.5)):
            if name in spec["generators"]:
                loads[name] = [v + horizon * (f-v) for v,f in zip(loads["visible"], loads["forecast"])]
        if "weighted_forecast" in spec["generators"]:
            factor = sum(loads["visible"]) / max(1e-9, sum(loads["urgent"]))
            loads["weighted_forecast"] = [f + 0.65 * (factor*u-v) for f,u,v in
                                          zip(loads["forecast"], loads["urgent"], loads["visible"])]
        keep = ((), base)
        anchor = keep
        candidates = {}
        anchor_name = next((name for name in spec["generators"] if name in FORECASTS), None)
        for name in spec["generators"]:
            plans = self.neighbors(view, base, loads) if name == "neighbors" else [shop.resource_action(view, base, load=loads[name])]
            if name == anchor_name:
                anchor = plans[0]
            for moves, layout in plans:
                candidates.setdefault(tuple(sorted(moves)), (moves, layout))
        # The forecast plan anchors the expert seed. Otherwise KEEP is the default.
        ordered = {tuple(sorted(anchor[0])): anchor, (): keep}
        ordered.update(candidates)
        plans = list(ordered.values())
        if len(plans) == 1 or spec["layout"] in ("0", "0.0"):
            return self.starts(view, anchor[0])
        outcomes = self.project(state, [x[1] for x in plans])
        h = shop.horizon
        need_clear = "clear" in spec["layout"] or "bottle" in spec["layout"]
        features = []
        for (moves, layout), (twt, flow) in zip(plans, outcomes, strict=True):
            times = shop.clearance_times(layout, loads["forecast"], state.time) if need_clear else (0.,)
            travel = 0.
            for kind, rid, to in moves:
                robot = kind == "robot"
                source = (state.robots if robot else state.workers)[rid].physical_cell
                travel += shop.travel[robot][rid][source][to]
            features.append((twt/h, flow/h, sum(times)/(len(times)*h), max(times)/h, travel/h))
        def price(i):
            f = features[i]
            deltas = [a-b for a,b in zip(f[:4], features[0][:4], strict=True)]
            moves = plans[i][0]
            return self.program.layout(*deltas, f[4], len(moves), int(not moves), n, late)
        prices = [price(i) for i in range(len(plans))]
        best = min(range(len(prices)), key=prices.__getitem__)
        choice = best if prices[0] - prices[best] > spec["margin"] else 0
        return self.starts(view, plans[choice][0])
