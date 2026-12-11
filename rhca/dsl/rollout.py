"""Rollout of the visible backlog under a fixed resource layout.

Given the released, unfinished orders of a state (plus optional anticipated
orders) and a candidate layout, the remaining operations are dispatched
greedily by ATC (or by the program's own priority) until every order is
complete. The result is the projected total tardiness and total remaining
completion time. A program compares candidate layouts, and optionally
candidate first starts, by these two numbers.

The procedure is event-driven: jobs waiting at a stage and idle cells of a
stage are kept in ordered lists, so one dispatch step visits only the jobs
that can start now. Its results are identical to the reference
implementation of the first study (tests/oracle_rollout.py), which scanned
every job at every step.
"""

import math
from bisect import insort
from heapq import heapify, heappop, heappush

from rhca.sim.entities import OperationStatus

READY, BLOCKED, PROCESSING = (
    OperationStatus.READY,
    OperationStatus.BLOCKED,
    OperationStatus.PROCESSING,
)

INFEASIBLE = "Visible backlog cannot complete under a proposed layout"


def visible_jobs(shop, state):
    """Jobs of the released, unfinished orders.

    A job is (order, route, ready time). The route lists the pending operations
    as (operation id, stage, minimum work after this operation); the ready time
    is the finish time of the order's operation in process, or the current time.
    """
    orders = {order.order_id: order for order in state.orders}
    ready_at, pending = {}, {}
    for op in state.operations:
        status = op.status
        if status is PROCESSING:
            ready_at[op.order_id] = state.cells[op.assigned_cell].busy_until
        elif status is READY or status is BLOCKED:
            pending.setdefault(op.order_id, []).append(op)
    jobs = []
    minimum = shop.minimum
    for oid, ops in pending.items():
        route = []
        tail = 0.0
        for op in sorted(ops, key=lambda op: -op.route_position):
            route.append((op.operation_id, op.stage, tail))
            tail += minimum[op.product_type, op.stage]
        jobs.append((orders[oid], tuple(reversed(route)), ready_at.get(oid, state.time)))
    return jobs


def backlog_outcomes(
    shop,
    state,
    layouts,
    atc_k,
    priority=None,
    *,
    prefixes=None,
    forecast_jobs=(),
    due_buffer=0.0,
    jobs=None,
):
    """Projected (tardiness, remaining completion time) of the backlog per layout.

    ``prefixes`` optionally gives, per layout, operation starts that are fixed
    at the current time before the greedy continuation. ``priority`` replaces
    the ATC index by ``priority(weight, duration, mean_duration, tail, due, now)``.
    """
    if jobs is None:
        jobs = visible_jobs(shop, state)
    if forecast_jobs:
        jobs = [*jobs, *forecast_jobs]
    count = len(jobs)
    products = [order.product_type for order, _, _ in jobs]
    weights = [order.weight for order, _, _ in jobs]
    dues = [order.due_date for order, _, _ in jobs]
    routes = [route for _, route, _ in jobs]
    lengths = [len(route) for route in routes]
    ready0 = [start for _, _, start in jobs]
    operations = sum(lengths)
    first_ops = {route[0][0]: j for j, route in enumerate(routes)} if prefixes else {}
    origin = state.time
    stage_cells = shop.cells
    cell_stage = shop.cell_stage
    stages = range(len(stage_cells))
    inf = math.inf
    log = math.log
    tables = {}

    def drain(layout, prefix):
        workers, robots, available = layout
        table = tables.get(id(layout))
        if table is None:
            rows = [
                shop.duration_row(cell_stage[c], workers[c], robots[c])
                for c in range(len(cell_stage))
            ]
            table = tables[id(layout)] = (
                [None if row is None else row[0] for row in rows],
                [None if row is None else row[1] for row in rows],
            )
        times_of, logs_of = table
        free = available.copy()
        ready = ready0.copy()
        cursor = [0] * count
        now, cost, flow = origin, 0.0, 0.0
        remaining = operations
        # A tested first dispatch must start now under this exact layout.
        # Later operation choices use the same greedy continuation in every trial.
        for start in prefix:
            j = first_ops[start.operation_id]
            cell = start.cell_id
            if cursor[j] or ready[j] > now or free[cell] > now:
                raise ValueError("Infeasible visible dispatch prefix")
            duration = shop.duration(products[j], routes[j][0][1], workers[cell], robots[cell])
            if duration is None:
                raise ValueError("Incompatible visible dispatch prefix")
            ready[j] = free[cell] = now + duration
            cursor[j] = 1
            remaining -= 1
            if lengths[j] == 1:
                cost += weights[j] * max(0.0, ready[j] - dues[j] + due_buffer)
                flow += weights[j] * duration

        # Next operation of every unfinished job.
        op_id, stage_of, tail_of = [0] * count, [0] * count, [0.0] * count
        waiting = [[] for _ in stages]  # jobs that can start now, by stage, ascending
        future = []  # (ready time, job) of jobs that become ready later
        for j in range(count):
            if cursor[j] < lengths[j]:
                op_id[j], stage_of[j], tail_of[j] = routes[j][cursor[j]]
                if ready[j] <= now:
                    waiting[stage_of[j]].append(j)
                else:
                    future.append((ready[j], j))
        heapify(future)
        idle = [[] for _ in stages]  # usable cells that are free now, by stage, ascending
        busy = []  # (free time, cell) of usable cells that become free later
        for stage, cells in enumerate(stage_cells):
            for c in cells:
                if times_of[c] is not None:
                    if free[c] <= now:
                        idle[stage].append(c)
                    else:
                        busy.append((free[c], c))
        heapify(busy)
        hot = {s for s in stages if waiting[s] and idle[s]}  # stages where a start is possible

        native = priority is None
        while remaining:
            best = None
            durations, candidates = [], []
            if hot:
                # Candidate order: ascending job, then ascending cell (as in the reference).
                if len(hot) == 1:
                    for s in hot:
                        group = waiting[s]
                    if native and len(group) == 1 and len(idle[s]) == 1:
                        # One waiting job and one free cell: no ranking is needed.
                        j, c = group[0], idle[s][0]
                        time = times_of[c][products[j]]
                        if time is not None:
                            best = (j, c, time)
                        group = ()
                else:
                    group = sorted(j for s in hot for j in waiting[s])
                for j in group:
                    p = products[j]
                    for c in idle[stage_of[j]]:
                        time = times_of[c][p]
                        if time is not None:
                            durations.append(time)
                            candidates.append((j, c, time))
            if best is not None:
                pass
            elif not candidates:
                upcoming = min(busy[0][0] if busy else inf, future[0][0] if future else inf)
                if upcoming == inf:
                    raise ValueError(INFEASIBLE)
                now = upcoming
                while busy and busy[0][0] <= now:
                    c = heappop(busy)[1]
                    s = cell_stage[c]
                    insort(idle[s], c)
                    if waiting[s]:
                        hot.add(s)
                while future and future[0][0] <= now:
                    j = heappop(future)[1]
                    s = stage_of[j]
                    insort(waiting[s], j)
                    if idle[s]:
                        hot.add(s)
                continue
            elif native:
                if len(candidates) == 1:
                    best = candidates[0]
                else:
                    denominator = atc_k * sum(durations) / len(durations)
                    for item in candidates:
                        j, c, time = item
                        slack = dues[j] - now - time - tail_of[j]
                        if slack < 0.0:
                            slack = 0.0
                        weight = weights[j]
                        value = (
                            logs_of[c][products[j]] if weight == 1 else log(weight / time)
                        ) - slack / denominator
                        if best is None or value > best_value:
                            best, best_value = item, value
                        elif value == best_value:
                            k = best[0]
                            if (-dues[j], -op_id[j], -c) > (-dues[k], -op_id[k], -best[1]):
                                best = item
            else:
                mean_p = atc_k * sum(durations) / len(durations) / atc_k
                for item in candidates:
                    j, c, time = item
                    value = priority(weights[j], time, mean_p, tail_of[j], dues[j], now)
                    if best is None or value > best_value:
                        best, best_value = item, value
                    elif value == best_value:
                        k = best[0]
                        if (-dues[j], -op_id[j], -c) > (-dues[k], -op_id[k], -best[1]):
                            best = item

            j, c, time = best
            finish = now + time
            ready[j] = free[c] = finish
            cursor[j] += 1
            remaining -= 1
            stage = stage_of[j]
            waiting[stage].remove(j)
            idle[stage].remove(c)
            if not (waiting[stage] and idle[stage]):
                hot.discard(stage)
            heappush(busy, (finish, c))
            if cursor[j] == lengths[j]:
                cost += weights[j] * max(0.0, finish - dues[j] + due_buffer)
                flow += weights[j] * (finish - origin)
            else:
                op_id[j], stage_of[j], tail_of[j] = routes[j][cursor[j]]
                heappush(future, (finish, j))
        return cost, flow

    if prefixes is None:
        return [drain(layout, ()) for layout in layouts]
    return [drain(layout, prefix) for layout, prefix in zip(layouts, prefixes, strict=True)]
