"""Learn the marginal terminal tardiness of legal Flow-ATC reconfigurations."""
from dataclasses import dataclass
import math

import torch
from torch import nn

from .config import project_config
from .flow_clearance import FlowClearancePolicy, joint_action
from .graph import GraphEncoder, with_reservations
from .policies import BetaView, dispatch_atc_after


@dataclass
class FlowDecision:
    graph: object
    stages: torch.Tensor  # plan, stage, (three initial times, three changes)
    legs: torch.Tensor  # move features
    links: torch.Tensor  # local plan, resource type, resource, source cell, target cell
    visible_delta: torch.Tensor | None = None


class FlowCandidates(FlowClearancePolicy):
    def __init__(self, equipment):
        super().__init__(equipment)
        self.travel = (equipment.worker_relocation_time, equipment.robot_relocation_time)

    def urgent_work(self, state):
        orders = {order.order_id: order for order in state.orders}
        pending = {}
        for op in state.operations:
            if op.status.value in ("READY", "BLOCKED"):
                pending.setdefault(op.order_id, []).append(op)
        load = [0.] * len(self.cells)
        for order_id, ops in pending.items():
            order = orders[order_id]
            first = min(op.route_position for op in ops)
            remaining = sum(self.minimum[op.product_type, op.stage] for op in ops)
            slack = order.due_date - state.time - remaining
            pressure = order.weight * (1. + max(0., min(2., 1. - slack / self.horizon)))
            for op in ops:
                load[op.stage] += pressure * self.base[op.product_type][op.stage] / (1 + op.route_position - first) ** 2
        return load

    def proposals(self, view):
        state = view._last_state
        if not state.orders or not view.candidates().reconfigure_feasible:
            return [()], None
        base = self.current_layout(state)
        loads = (self.workload(state), self.workload(state, arrival_horizons=0.), self.urgent_work(state))
        anchor = self.resource_action(view, base, load=loads[0])
        alternatives = [anchor, ((), base)]
        alternatives.extend(self.resource_action(view, base, load=q) for q in loads[1:])
        plans, layouts = [], []
        seen = set()
        for moves, layout in alternatives:
            key = tuple(sorted(moves))
            if key not in seen:
                seen.add(key)
                plans.append(moves)
                layouts.append(layout)
        return plans, (base, layouts, loads) if len(plans) > 1 else None

    def visible_costs(self, state, layouts, atc_k):
        """Drain only observed jobs under ATC with each post-move layout held fixed."""
        outcomes = self.backlog_outcomes(state, layouts, atc_k)
        costs = [tardiness for tardiness, _ in outcomes]
        return torch.tensor([(c - costs[0]) / self.horizon for c in costs], dtype=torch.float32)

    def backlog_outcomes(self, state, layouts, atc_k, priority=None, *,
                         prefixes=None, forecast_jobs=(), due_buffer=0.0):
        """Return projected weighted tardiness and weighted remaining completion time per layout."""
        orders = {order.order_id: order for order in state.orders}
        ready_at, pending = {}, {}
        for op in state.operations:
            if op.status.value == "PROCESSING":
                ready_at[op.order_id] = state.cells[op.assigned_cell].busy_until
            elif op.status.value in ("READY", "BLOCKED"):
                pending.setdefault(op.order_id, []).append(op)
        jobs = []
        for oid, ops in pending.items():
            order = orders[oid]
            route = []
            tail = 0.
            for op in sorted(ops, key=lambda op: -op.route_position):
                route.append((op.operation_id, op.stage, tail))
                tail += self.minimum[op.product_type, op.stage]
            jobs.append((order, tuple(reversed(route)), ready_at.get(oid, state.time)))

        jobs.extend(forecast_jobs)
        first_ops = {route[0][0]: j for j, (_, route, _) in enumerate(jobs)} if prefixes else {}

        def drain(layout, prefix):
            workers, robots, available = layout
            free = available.copy()
            ready = [start for _, _, start in jobs]
            cursors = [0] * len(jobs)
            now, cost, flow = state.time, 0., 0.
            remaining = sum(len(route) for _, route, _ in jobs)
            # A tested first dispatch must start now under this exact layout.
            # Later operation choices use the same greedy continuation in every trial.
            for start in prefix:
                j = first_ops[start.operation_id]
                order, route, _ = jobs[j]
                cell = start.cell_id
                if cursors[j] or ready[j] > now or free[cell] > now:
                    raise ValueError("Infeasible visible dispatch prefix")
                duration = self.duration(order.product_type, route[0][1], workers[cell], robots[cell])
                if duration is None:
                    raise ValueError("Incompatible visible dispatch prefix")
                ready[j] = free[cell] = now + duration
                cursors[j] = 1
                remaining -= 1
                if len(route) == 1:
                    cost += order.weight * max(0., ready[j] - order.due_date + due_buffer)
                    flow += order.weight * duration
            while remaining:
                choices = []
                for j, (order, route, _) in enumerate(jobs):
                    if cursors[j] == len(route) or ready[j] > now:
                        continue
                    operation, stage, tail = route[cursors[j]]
                    for cell in self.cells[stage]:
                        if free[cell] <= now:
                            time = self.duration(order.product_type, stage, workers[cell], robots[cell])
                            if time is not None:
                                slack = max(0., order.due_date - now - time - tail)
                                choices.append((j, cell, time, order.weight, slack, order.due_date, operation, tail))
                if not choices:
                    times = [t for t in free if t > now]
                    times.extend(ready[j] for j, (_, route, _) in enumerate(jobs)
                                 if cursors[j] < len(route) and ready[j] > now)
                    if not times:
                        raise ValueError("Visible backlog cannot complete under a proposed layout")
                    now = min(times)
                    continue
                denominator = atc_k * sum(option[2] for option in choices) / len(choices)
                if priority is None:
                    chosen = max(choices, key=lambda x: (math.log(x[3] / x[2]) - x[4] / denominator, -x[5], -x[6], -x[1]))
                else:
                    mean_p = denominator / atc_k
                    chosen = max(choices, key=lambda x: (priority(x[3], x[2], mean_p, x[7], x[5], now),
                                                         -x[5], -x[6], -x[1]))
                j, cell, time = chosen[:3]
                ready[j] = free[cell] = now + time
                cursors[j] += 1
                remaining -= 1
                order, route, _ = jobs[j]
                if cursors[j] == len(route):
                    cost += order.weight * max(0., ready[j] - order.due_date + due_buffer)
                    flow += order.weight * (ready[j] - state.time)
            return cost, flow

        # Completed orders and final operations already processing add the same
        # constant under every layout. Center before converting to float32.
        if prefixes is None:
            return [drain(layout, ()) for layout in layouts]
        return [drain(layout, prefix) for layout, prefix in zip(layouts, prefixes, strict=True)]

    def observe(self, view, plans, context, *, atc_k=None):
        state = view._last_state
        base, layouts, loads = context

        def stage_times(layout):
            columns = [self.clearance_times(layout, load, state.time) for load in loads]
            return torch.tensor(list(zip(*columns)), dtype=torch.float32).div_(self.horizon).log1p_()

        before = stage_times(base)
        features, legs, links = [], [], []
        for i, (moves, layout) in enumerate(zip(plans, layouts, strict=True)):
            features.append(torch.cat((before, stage_times(layout) - before), dim=1))
            for kind, resource, target in moves:
                robot = int(kind == "robot")
                resource_view = (state.workers, state.robots)[robot][resource]
                source = resource_view.physical_cell
                travel = self.travel[robot][resource][source][target]
                speeds = []
                for cell in (source, target):
                    stage = state.cells[cell].stage
                    rates = []
                    for workers, robots, _ in (base, layout):
                        p = self.duration(0, stage, workers[cell], robots[cell])
                        rates.append(self.base[0][stage] / p if p is not None else 0.)
                    speeds.append(rates[1] - rates[0])
                links.append((i, robot, resource, source, target))
                legs.append((1 - robot, robot, travel / self.horizon, *speeds))
        stages = torch.stack(features)
        if not torch.isfinite(stages).all():
            raise ValueError("A proposed layout leaves positive work without executable capacity")
        visible_delta = None if atc_k is None else self.visible_costs(state, layouts, atc_k)
        return FlowDecision(with_reservations(view.graph(), state), stages,
                            torch.tensor(legs, dtype=torch.float32).reshape(-1, 5),
                            torch.tensor(links, dtype=torch.long).reshape(-1, 5), visible_delta)


class FlowActionValue(nn.Module):
    """Combine stage-clearance and movement costs with an optional visible-backlog projection."""

    def __init__(self, options, reference, *, edges=True, hidden=24, layers=2, visible_prior=False):
        super().__init__()
        self.edges, self.hidden, self.layers = edges, hidden, layers
        self.visible_prior = visible_prior
        self.encoder = GraphEncoder(project_config(options), reference, dict(hidden=hidden, layers=layers),
                                    "full" if edges else "node_only")
        self.price = nn.Sequential(nn.Linear(hidden + 3, hidden), nn.Tanh(), nn.Linear(hidden, 3))
        self.move_cost = nn.Sequential(nn.Linear(3 * hidden + 5, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        if visible_prior:
            self.prior_weight = nn.Linear(len(self.encoder.types) * hidden, 1)
            for head in (self.prior_weight, self.price[-1], self.move_cost[-1]):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def forward(self, decisions):
        pooled, nodes, graph = self.encoder([d.graph for d in decisions])
        device = nodes["stage"].device
        stage_ids, stage_rows, plan_ids = [], [], []
        leg_rows, leg_plans, resource_ids, source_cells, target_cells = [], [], [], [], []
        # Worker and robot embeddings share a readout space but retain typed graph messages.
        resources = torch.cat((nodes["worker"], nodes["robot"]))
        sizes = [d.stages.shape[0] for d in decisions]
        offsets = {k: graph.nodes[k].ptr.tolist() for k in ("stage", "cell", "worker", "robot")}
        offset = 0
        for i, decision in enumerate(decisions):
            actions, stages, _ = decision.stages.shape
            stage_rows.append(decision.stages.flatten(0, 1))
            stage_ids.append((offsets["stage"][i] + torch.arange(stages)).repeat(actions))
            plan_ids.append((offset + torch.arange(actions)).repeat_interleave(stages))
            plan, robot, rid, source, target = decision.links.T
            type_offset = torch.where(robot.bool(), len(nodes["worker"]) + offsets["robot"][i], offsets["worker"][i])
            leg_rows.append(decision.legs)
            leg_plans.append(plan + offset)
            resource_ids.append(rid + type_offset)
            source_cells.append(source + offsets["cell"][i])
            target_cells.append(target + offsets["cell"][i])
            offset += actions

        def packed(parts):
            return torch.cat(parts).to(device)

        physical = packed(stage_rows)
        prices = self.price(torch.cat((nodes["stage"][packed(stage_ids)], physical[:, :3]), dim=1))
        values = prices.new_zeros(offset).index_add(0, packed(plan_ids), (prices * physical[:, 3:]).sum(1))
        leg_inputs = torch.cat((resources[packed(resource_ids)], nodes["cell"][packed(source_cells)],
                                nodes["cell"][packed(target_cells)], packed(leg_rows)), dim=1)
        values = values.index_add(0, packed(leg_plans), self.move_cost(leg_inputs).flatten())
        centered = [part - part[0] for part in values.split(sizes)]
        if self.visible_prior:
            weights = 2 * torch.sigmoid(self.prior_weight(pooled).flatten())
            return [v + w * d.visible_delta.to(device) for v, w, d in zip(centered, weights, decisions, strict=True)]
        return centered


class GraphFlowPolicy:
    def __init__(self, network, options, margin=0.05):
        self.network, self.options, self.margin = network, options, margin

    def reset(self, env):
        self.builder = FlowCandidates(env.sim.instance)
        self.opportunities = self.overrides = 0

    @torch.inference_mode()
    def act(self, env):
        view = BetaView(env)
        plans, context = self.builder.proposals(view)
        index = 0
        if context is not None:
            self.opportunities += 1
            atc_k = self.options["atc_k"] if self.network.visible_prior else None
            costs = self.network([self.builder.observe(view, plans, context, atc_k=atc_k)])[0]
            candidate = int(costs.argmin())
            if costs[candidate].item() < -self.margin:
                index = candidate
                self.overrides += 1
        return dispatch_atc_after(view, self.options["atc_k"], joint_action(plans[index]))

    @classmethod
    def from_checkpoint(cls, path, options, reference_graph):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["format"] != "flow-action-value-1":
            raise ValueError("Incompatible Flow action-value checkpoint")
        network = FlowActionValue(options, reference_graph, **checkpoint["model"])
        network.load_state_dict(checkpoint["weights"])
        return cls(network.eval(), options, checkpoint["margin"])
