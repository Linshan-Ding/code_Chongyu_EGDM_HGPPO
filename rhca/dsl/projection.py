"""Look-ahead settings of a program leaf and anticipated arrivals.

``arrivals``  number of anticipated future orders added to a rollout
``starts``    number of top-ranked operation starts tested by rollout (0: none)
``buffer``    safety margin added to projected lateness, in route-work units
"""

from collections import Counter
from statistics import median
from types import SimpleNamespace

DEFAULT = {"arrivals": 0, "starts": 0, "buffer": 0.0}
VALUES = {
    "arrivals": (0, 1, 2, 3),
    "starts": (0, 2, 4, 8),
    "buffer": (0.0, 0.1, 0.25, 0.5),
}


def projection_settings(settings):
    if not isinstance(settings, dict) or settings.keys() - DEFAULT.keys():
        raise ValueError("Unknown visible projection setting")
    out = dict(DEFAULT, **settings)
    for name, value in out.items():
        types = (int, float) if name == "buffer" else (int,)
        if type(value) not in types or value not in VALUES[name]:
            raise ValueError(f"Invalid projection value for {name}")
    return out


def anticipated_jobs(shop, state, count):
    """Deterministic demand scenarios from released orders and the equipment catalog."""
    if not count or not state.orders:
        return ()
    recent = sorted(state.orders, key=lambda j: (j.release_time, j.order_id))[-12:]
    scale = shop.horizon
    gap = (
        recent[-1].release_time - recent[0].release_time + 2 * scale / shop.cell_count
    ) / (len(recent) + 1)
    first = max(0.25 * gap, recent[-1].release_time + gap - state.time)
    route_lengths = [
        sum(shop.minimum[p, s] for s in route) for p, route in enumerate(shop.routes)
    ]
    allowance = median(
        (j.due_date - j.release_time) / route_lengths[j.product_type] for j in recent
    )
    frequencies = Counter(j.product_type for j in recent)
    # Allocate scenarios proportionally, with deterministic family tie breaking.
    allocated = Counter()
    op_id = max((op.operation_id for op in state.operations), default=-1) + 1
    jobs = []
    for i in range(count):
        p = max(
            range(len(shop.routes)),
            key=lambda k: ((frequencies[k] + 1) / (allocated[k] + 1), -k),
        )
        allocated[p] += 1
        release = state.time + first + i * gap
        order = SimpleNamespace(
            product_type=p, weight=1.0, due_date=release + allowance * route_lengths[p]
        )
        route = []
        tail = route_lengths[p]
        for stage in shop.routes[p]:
            tail -= shop.minimum[p, stage]
            route.append((op_id, stage, max(0.0, tail)))
            op_id += 1
        jobs.append((order, tuple(route), release))
    return jobs
