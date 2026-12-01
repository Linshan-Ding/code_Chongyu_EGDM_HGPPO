"""Event-driven resource allocation and dispatch for total weighted tardiness.

The policy uses the equipment catalog, arrived orders, machine availability and
the simulator's shared feasibility masks. Construct it once per instance, then
call act(env) at each decision event.
"""
from functools import cache
import math

from environment.masks import InvalidActionError, validate_composite_action
from environment.state import CompositeAction, ResourceAssignment, ScheduleAssignment


def joint_action(moves=(), starts=()):
    workers = tuple(ResourceAssignment(rid, cell) for kind, rid, cell in moves if kind == "worker")
    robots = tuple(ResourceAssignment(rid, cell) for kind, rid, cell in moves if kind == "robot")
    return CompositeAction(bool(moves), workers, robots, tuple(starts))


class PlantModel:
    """Static processing times and projected cell availability after legal moves."""

    def __init__(self, equipment):
        self.cells = tuple(tuple(i for i, stage in enumerate(equipment.cell_stage) if stage == s)
                           for s in range(equipment.num_stages))

        @cache
        def duration(product, stage, worker, robot):
            if worker is None and robot is None:
                return None
            if robot is None:
                return equipment.processing_time_h(product, stage, worker)
            if worker is None:
                return equipment.processing_time_r(product, stage, robot)
            return equipment.processing_time_hr(product, stage, worker, robot)

        self.duration = duration
        self.minimum = {(p, s): equipment.minimum_processing_time(p, s)
                        for p, route in enumerate(equipment.product_routes) for s in route}

    @staticmethod
    def current_layout(state):
        workers, robots, available = [], [], []
        for cell in state.cells:
            worker, robot = cell.configured_worker, cell.configured_robot
            free = max(state.time, cell.busy_until or state.time)
            if cell.reserved_worker is not None:
                worker = cell.reserved_worker
                free = max(free, state.workers[worker].busy_until)
            if cell.reserved_robot is not None:
                robot = cell.reserved_robot
                free = max(free, state.robots[robot].busy_until)
            workers.append(worker)
            robots.append(robot)
            available.append(free)
        return workers, robots, available

    @staticmethod
    def moved_layout(env, base, moves):
        try:
            plan = validate_composite_action(env.sim, joint_action(moves))
        except InvalidActionError:
            return None
        workers, robots, available = (v.copy() for v in base)
        for changes, slots in ((plan.worker_changes, workers), (plan.robot_changes, robots)):
            for change in changes:
                if change.old_configured_cell is not None:
                    slots[change.old_configured_cell] = None
            for change in changes:
                if change.target_cell is None:
                    continue
                slots[change.target_cell] = change.resource_id
                available[change.target_cell] = max(available[change.target_cell],
                                                    env._last_state.time + change.relocation_time)
        return workers, robots, available


class FlowClearancePolicy(PlantModel):
    """Balance expected stage-clearance times and dispatch by weighted modified due dates."""

    def __init__(self, equipment):
        super().__init__(equipment)
        self.routes = equipment.product_routes
        self.base = equipment.base_process_time
        self.horizon = sum(self.minimum[p, s] for p, route in enumerate(self.routes) for s in route) / len(self.routes)
        self.cell_count = equipment.num_cells

    def workload(self, state, *, arrival_horizons=1.0):
        # Estimate one route-length horizon of demand from the released-order history.
        # Two prior arrival gaps stabilize the estimate at startup.
        recent = sorted(state.orders, key=lambda order: order.release_time)[-12:]
        span = state.time - recent[0].release_time
        count = min(2 * self.cell_count, self.horizon * (len(recent) + 1)
                    / (span + 2 * self.horizon / self.cell_count))
        frequencies = [1] * len(self.routes)  # One prior count per product family.
        for order in recent:
            frequencies[order.product_type] += 1
        observations = sum(frequencies)
        load = [0.] * len(self.cells)
        for product, route in enumerate(self.routes):
            expected = arrival_horizons * count * frequencies[product] / observations
            for stage in route:
                load[stage] += expected * self.base[product][stage]
        # Downstream work contributes less while preceding operations are unfinished.
        # Work in progress is charged through cell availability in clearance_cost.
        first = {}
        for op in state.operations:
            if op.status.value != "DONE":
                first[op.order_id] = min(first.get(op.order_id, op.route_position), op.route_position)
        for op in state.operations:
            if op.status.value in ("READY", "BLOCKED"):
                upstream = op.route_position - first[op.order_id]
                load[op.stage] += self.base[op.product_type][op.stage] / (1 + upstream)
        return load

    def clearance_times(self, layout, load, now):
        workers, robots, available = layout
        # For each stage solve sum_i speed_i * max(0, T - available_i) = workload.
        # The instance's worker/robot speed multipliers at a stage are product-independent.
        times = []
        for stage, cells in enumerate(self.cells):
            if load[stage] <= 0.:
                times.append(0.)
                continue
            releases = []
            for cell in cells:
                p = self.duration(0, stage, workers[cell], robots[cell])
                if p is not None:
                    releases.append((max(0., available[cell] - now), self.base[0][stage] / p))
            if not releases:
                times.append(math.inf)
                continue
            time, rate, work = 0., 0., load[stage]
            for start, speed in sorted(releases):
                if work <= (start - time) * rate:
                    break
                work -= (start - time) * rate
                time, rate = start, rate + speed
            times.append(time + work / rate)
        return times

    def clearance_cost(self, layout, load, now):
        cost = 0.
        for clearance in self.clearance_times(layout, load, now):
            cost += clearance ** 2
        return cost

    def resource_action(self, env, base, *, load=None):
        state = env._last_state
        masks = env.candidates()
        if not masks.reconfigure_feasible:
            return (), base
        if load is None:
            load = self.workload(state)
        moves, layout = (), base
        cost = self.clearance_cost(base, load, state.time)
        available_moves = [(kind, group.resource_id, target)
                           for kind, groups, resources in (("worker", masks.worker, state.workers),
                                                           ("robot", masks.robot, state.robots))
                           for group in groups for target in group.target_cells
                           if target != resources[group.resource_id].configured_cell]
        # A second move is scored jointly with the accepted first move.
        for _ in range(2):
            best_cost, best_move, best_layout = cost, None, layout
            for move in available_moves:
                if any(old[:2] == move[:2] for old in moves):
                    continue
                trial = self.moved_layout(env, base, moves + (move,))
                if trial is None:
                    continue
                trial_cost = self.clearance_cost(trial, load, state.time)
                if trial_cost < best_cost - 1e-8:
                    best_cost, best_move, best_layout = trial_cost, move, trial
            if best_move is None:
                break
            moves, layout, cost = moves + (best_move,), best_layout, best_cost
        return moves, layout

    def dispatch(self, state, moves, layout):
        workers, robots, available = layout
        orders = {order.order_id: order for order in state.orders}
        options = []
        for op in state.operations:
            if op.status.value != "READY":
                continue
            order = orders[op.order_id]
            tail = sum(self.minimum[op.product_type, s] for s in self.routes[op.product_type][op.route_position + 1:])
            for cell in self.cells[op.stage]:
                if available[cell] > state.time:
                    continue
                p = self.duration(op.product_type, op.stage, workers[cell], robots[cell])
                if p is not None:
                    modified_due = max(p + tail, order.due_date - state.time)
                    options.append((modified_due / order.weight, p, order.due_date, op.operation_id, cell))
        used, occupied, starts = set(), set(), []
        for _, _, _, operation, cell in sorted(options):
            if operation not in used and cell not in occupied:
                starts.append(ScheduleAssignment(operation, cell))
                used.add(operation)
                occupied.add(cell)
        return joint_action(moves, starts)

    def act(self, env):
        state = env._last_state
        if not state.orders:
            return CompositeAction.keep()
        moves, layout = self.resource_action(env, self.current_layout(state))
        return self.dispatch(state, moves, layout)
