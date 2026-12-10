"""Reference rollout: the first-study implementation, kept verbatim as a test oracle.

``backlog_outcomes`` in rhca/dsl/rollout.py must return exactly the same
values. ``self`` is the shop model.
"""
import math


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
