"""Observable state features used by switch conditions.

Four features are fixed at the first decision of an episode (they describe
the instance as seen from the first released orders); six features describe
the current shop state. All use released orders and current resources only.

  allowance         mean (due - now) / minimum route work of the first orders
  initial_slowdown  mean route time under the initial layout / minimum route work
  route_spread      mean (longest stage time / mean stage time) under the initial layout
  stages            number of stages
  backlog           number of released, unfinished orders
  queue             ready operations per cell
  late              share of unfinished orders that are past due
  urgent            share of unfinished orders due within one route-work unit
  concentration     share of ready operations at the busiest stage
  transit           share of resources that are relocating
"""

from collections import Counter
from statistics import mean

from rhca.sim.entities import OperationStatus

READY = OperationStatus.READY

STATIC = ("allowance", "initial_slowdown", "route_spread", "stages")
DYNAMIC = ("backlog", "queue", "late", "urgent", "concentration", "transit")
OBS = (*STATIC, *DYNAMIC)


def first_observation(state, equipment, shop):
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


def visible_features(state, horizon):
    active = [j for j in state.orders if not j.completed]
    ready = Counter(o.stage for o in state.operations if o.status is READY)
    return {
        "backlog": len(active),
        "queue": sum(ready.values()) / len(state.cells),
        "late": mean(j.due_date < state.time for j in active) if active else 0.0,
        "urgent": mean(j.due_date - state.time <= horizon for j in active) if active else 0.0,
        "concentration": max(ready.values(), default=0) / max(1, sum(ready.values())),
        "transit": mean(r.relocation_target is not None for r in (*state.workers, *state.robots)),
    }


def observation(first, state, horizon):
    """All features in ``OBS`` order."""
    now = visible_features(state, horizon)
    return tuple(first[n] for n in STATIC) + tuple(now[n] for n in DYNAMIC)
