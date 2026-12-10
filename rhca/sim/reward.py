"""Exact tardiness accounting between decision events.

Due dates are not decision events. If a due date lies strictly inside an
interval between two events, the tardiness rate is integrated exactly across
the crossing, so the interval rewards of an episode sum to minus the total
weighted tardiness of its orders.
"""

from __future__ import annotations

from rhca.problem.schema import AssemblyInstance
from rhca.sim.entities import OrderRuntime


def interval_twt_reward(
    instance: AssemblyInstance,
    orders: list[OrderRuntime],
    t0: float,
    t1: float,
) -> float:
    """Exact negative TWT integral over [t0, t1).

    During the open interval before the next event, any order that has arrived and
    is not yet completed accrues weight after its due date. Completion events occur
    at t1, so an order completing at t1 is unfinished throughout [t0, t1).
    """

    if t1 < t0:
        raise ValueError("t1 must be >= t0")
    # A positive interval accrues tardiness even at large absolute clock times.
    # Relative closeness here silently discards real objective contributions.
    if t1 == t0:
        return 0.0

    penalty = 0.0
    for runtime, data in zip(orders, instance.orders, strict=True):
        if not runtime.arrived or runtime.completed:
            continue
        late_start = max(float(t0), float(data.due_date))
        if t1 > late_start:
            penalty += float(data.weight) * (float(t1) - late_start)
    return -penalty


def final_twt(instance: AssemblyInstance, orders: list[OrderRuntime]) -> float:
    total = 0.0
    for runtime, data in zip(orders, instance.orders, strict=True):
        if runtime.completion_time is None:
            raise ValueError("final_twt requires all orders to be completed")
        total += float(data.weight) * max(
            0.0, float(runtime.completion_time) - float(data.due_date)
        )
    return total
