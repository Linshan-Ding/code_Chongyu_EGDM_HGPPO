"""Event policy using a resource-capacity estimate and explicit dispatch trials.

The policy sees only the equipment catalogue, current releases and in-progress
operations. All shortlisted moves are checked by the original simulator.
"""

import math
from collections import Counter
from statistics import median
from types import SimpleNamespace

from rhca.baselines.view import BetaView
from rhca.dsl.projection import anticipated_jobs
from rhca.dsl.rollout import backlog_outcomes, visible_jobs
from rhca.dsl.shop import ShopModel, joint_action
from rhca.sim.state import ScheduleAssignment

DEFAULT = {
    "window": 5,
    "forecast": 2,
    "capacity": 0.4,
    "flow": 0.12,
    "buffer": 0.1,
    "travel": 0.08,
    "wait": 0.0,
    "width": 10,
    "replace": True,
    "urgency": 2.0,
    "surge": 0.6,
}


def pressure(state, shop, window):
    """Demand change and work pressure, scaled to [0, 1] without case metadata."""
    if not window or len(state.orders) < window + 2:
        return 0.0
    last = state.orders[-window:]
    old = state.orders[-2 * window : -window]
    a, b = (Counter(j.product_type for j in part) for part in (last, old))
    distance = 0.5 * sum(
        abs(a[k] / len(last) - b[k] / len(old)) for k in a.keys() | b.keys()
    )
    prior = 2 * shop.horizon / shop.cell_count
    fast = (prior + state.time - last[0].release_time) / (len(last) + 1)
    slow = (prior + old[-1].release_time - old[0].release_time) / (len(old) + 1)
    rush = max(0.0, 1.0 - fast / slow)
    active = [j for j in state.orders if not j.completed]
    due = sum(j.due_date - state.time < shop.horizon for j in active)
    return min(
        1.0, max(0.0, distance - 0.35) + rush + 0.4 * min(1.0, due / len(shop.cells))
    )


def forecast(shop, state, count, window):
    """Shorten the observation window when arrival intensity or product mix changes."""
    if not count:
        return ()
    if not window:
        return anticipated_jobs(shop, state, count)
    orders = state.orders
    recent = orders[-window:]
    previous = orders[-window * 2 : -window]
    last = recent[-1].release_time
    rate = (len(recent) + 1) / (
        last - recent[0].release_time + 2 * shop.horizon / shop.cell_count
    )
    cur = Counter(j.product_type for j in recent)
    prior = Counter(j.product_type for j in previous)
    if len(previous) >= 2:
        prev_rate = (len(previous) + 1) / (
            previous[-1].release_time
            - previous[0].release_time
            + 2 * shop.horizon / shop.cell_count
        )
        distance = 0.5 * sum(
            abs(cur[k] / len(recent) - prior[k] / len(previous))
            for k in cur.keys() | prior.keys()
        )
        inertia = (
            0.75 * max(0.0, 1 - distance) * min(rate / prev_rate, prev_rate / rate)
        )
        rate = (rate + inertia * prev_rate) / (1 + inertia)
    else:
        inertia = 0.0
    gap = 1 / rate
    families = range(len(shop.routes))
    weights = [cur[k] + inertia * prior[k] + 0.45 for k in families]
    allocated = Counter()
    lengths = [sum(shop.minimum[k, s] for s in shop.routes[k]) for k in families]
    allowance = median(
        (o.due_date - o.release_time) / lengths[o.product_type] for o in recent
    )
    op = -1
    jobs = []
    for i in range(count):
        k = max(families, key=lambda k: weights[k] / (1 + allocated[k]))
        allocated[k] += 1
        start = max(state.time + 0.3 * gap, last + gap) + i * gap
        dummy = SimpleNamespace(
            product_type=k, weight=1.0, due_date=start + allowance * lengths[k]
        )
        tail = lengths[k]
        route = []
        for s in shop.routes[k]:
            tail -= shop.minimum[k, s]
            route.append((op, s, max(0.0, tail)))
            op -= 1
        jobs.append((dummy, tuple(route), start))
    return jobs


class Responsive:
    def __init__(self, settings):
        self.initial = DEFAULT | settings
        self.p = self.initial

    def reset(self, env):
        self.shop = ShopModel(env.sim.instance)
        self.speeds = {}
        self.counters = Counter()

    def speed(self, cell, w, r):
        shop = self.shop
        s = shop.cell_stage[cell]
        key = (s, w, r)
        if key not in self.speeds:
            d = shop.duration(0, s, w, r)
            self.speeds[key] = 0.0 if d is None else shop.base[0][s] / d
        return self.speeds[key]

    def loads(self, state, jobs, ghosts):
        shop = self.shop
        visible = [0.0] * len(shop.cells)
        near = [0.0] * len(shop.cells)
        for job, route, ready in jobs:
            for i, (_, s, _) in enumerate(route):
                duration = shop.base[job.product_type][s]
                visible[s] += duration / (1.0 + 0.35 * i)
                near[s] += duration / (1.0 + 2 * i)
        for job, route, _ in ghosts:
            for _, s, _ in route:
                visible[s] += shop.base[job.product_type][s] * 0.75
        history = state.orders[-12:]
        for order in history:
            for s in shop.routes[order.product_type]:
                visible[s] += 1.5 * shop.base[order.product_type][s] / len(history)
        return visible, near

    def layouts(self, view, base, jobs, ghosts):
        shop = self.shop
        p = self.p
        state = view._last_state
        now = state.time
        masks = view.candidates()
        w, r, avail = base
        loads, near = self.loads(state, jobs, ghosts)
        speed = [self.speed(i, w[i], r[i]) for i in range(len(w))]
        cap = [sum(speed[c] for c in cells) for cells in shop.cells]
        speed_cost = [v / max(0.001, c) for v, c in zip(loads, cap, strict=True)]
        peak = max(1.0, max(speed_cost))
        proposals = []
        for k, kind, groups, resources, current, alternate in (
            (0, "worker", masks.worker, state.workers, w, r),
            (1, "robot", masks.robot, state.robots, r, w),
        ):
            idle = {g.resource_id for g in groups}
            for g in groups:
                rid = g.resource_id
                res = resources[rid]
                src = res.configured_cell
                if src is not None:
                    old_s = shop.cell_stage[src]
                    residual = (
                        self.speed(src, None, r[src])
                        if k == 0
                        else self.speed(src, w[src], None)
                    )
                    loss = speed[src] - residual
                    if cap[old_s] - loss < 0.01:
                        continue
                else:
                    old_s = -1
                    loss = 0.0
                targets = [(c, False) for c in g.target_cells if c != src]
                if p["replace"]:
                    # An incumbent may detach first if legal coverage remains.
                    targets.extend(
                        (c, True)
                        for c, occupant in enumerate(current)
                        if c != src
                        and occupant in idle
                        and alternate[c] is not None
                        and avail[c] <= now
                        and state.cells[c].busy_until in (None, 0.0, now)
                    )
                for c, replace in targets:
                    s = shop.cell_stage[c]
                    after = (
                        self.speed(c, rid, r[c]) if not k else self.speed(c, w[c], rid)
                    )
                    if not after:
                        continue
                    gain = after - speed[c]
                    if replace and gain <= 0.005:
                        continue
                    trip = shop.travel[k][rid][res.physical_cell][c]
                    moves = ((kind, rid, c),)
                    if replace:
                        moves = ((kind, current[c], -1), *moves)
                    if s == old_s:
                        gain -= loss
                    if cap[s] + gain <= 0.001:
                        continue
                    long = (
                        loads[s]
                        * gain
                        / (cap[s] * (cap[s] + gain))
                        * (0.35 + speed_cost[s] / peak)
                    )
                    short = near[s] * gain / (cap[s] * (cap[s] + gain))
                    if old_s >= 0 and old_s != s:
                        factor = loss / (cap[old_s] * (cap[old_s] - loss))
                        long -= (
                            loads[old_s] * factor * (0.35 + speed_cost[old_s] / peak)
                        )
                        short -= near[old_s] * factor
                    charge = trip * after / (cap[s] + gain)
                    proposals.append(
                        (long - 0.6 * charge, short - 0.35 * charge, moves, trip)
                    )
        # Preserve alternatives for imminent work and changing capacity needs.
        plans = [((), base, 0.0)]
        singles = []
        seen = set()
        ordered = [sorted(proposals, key=lambda row: -row[i]) for i in (0, 1)]
        for pair in zip(*ordered, strict=True):
            for _, _, moves, trip in pair:
                if moves in seen:
                    continue
                seen.add(moves)
                layout = shop.moved_layout(view, base, moves)
                if layout is not None:
                    plans.append((moves, layout, trip))
                    if len(moves) == 1:
                        singles.append((moves[0], trip))
                if len(plans) > p["width"]:
                    break
            if len(plans) > p["width"]:
                break
        pairs = 0
        for i, (a, x) in enumerate(singles[:5]):
            for b, y in singles[:i]:
                if a[:2] == b[:2] or pairs >= 3:
                    continue
                layout = shop.moved_layout(view, base, (a, b))
                if layout is not None:
                    plans.append(((a, b), layout, x + y))
                    pairs += 1
        if len(plans) == 1:
            return plans[0][:2]
        prices = backlog_outcomes(
            shop,
            state,
            [pl[1] for pl in plans],
            p["urgency"],
            forecast_jobs=ghosts,
            due_buffer=p["buffer"] * shop.horizon,
            jobs=jobs,
        )

        def cost(i):
            _, layout, trip = plans[i]
            z, flow = prices[i]
            clear = shop.clearance_times(layout, loads, now)
            return (
                z
                + p["flow"] * flow
                + p["capacity"] * (0.6 * max(clear) + 0.4 * sum(clear) / len(clear))
                + p["travel"] * trip
            )

        best = min(range(len(plans)), key=cost)
        return plans[best][:2]

    def dispatch(self, state, layout, jobs, ghosts):
        shop, p = self.shop, self.p
        w, r, free = layout
        now = state.time
        choices = []
        for job, route, ready in jobs:
            if ready > now:
                continue
            oid, s, tail = route[0]
            for c in shop.cells[s]:
                if free[c] > now:
                    continue
                d = shop.duration(job.product_type, s, w[c], r[c])
                if d is not None:
                    choices.append(
                        (oid, c, d, job.due_date - now - d - tail, s, job.product_type)
                    )
        prefix = ()
        while choices:
            scale = p["urgency"] * sum(v[2] for v in choices) / len(choices)
            choices.sort(
                key=lambda v: (math.log(v[2]) + max(0.0, v[3]) / scale, v[0], v[1])
            )
            trials = choices[:8]
            if len(trials) > 1:
                costs = backlog_outcomes(
                    shop,
                    state,
                    [layout] * len(trials),
                    p["urgency"],
                    jobs=jobs,
                    prefixes=[
                        prefix + (ScheduleAssignment(v[0], v[1]),) for v in trials
                    ],
                    forecast_jobs=ghosts,
                    due_buffer=p["buffer"] * shop.horizon,
                )
                idx = min(
                    range(len(costs)), key=lambda i: costs[i][0] + 0.05 * costs[i][1]
                )
            else:
                idx = 0
            oid, c, d, _, s, k = trials[idx]
            # A busy or reserved faster cell must have a real, strictly future release.
            can_wait = (
                p["wait"]
                and len({v[0] for v in choices if v[4] == s}) == 1
                and any(
                    t > now
                    and (u := shop.duration(k, s, w[b], r[b])) is not None
                    and (t - now) * p["wait"] + u < d - 0.1
                    for b in shop.cells[s]
                    for t in (free[b],)
                )
            )
            if can_wait:
                self.counters["deferred"] += 1
                choices = [v for v in choices if v[0] != oid]
            else:
                prefix += (ScheduleAssignment(oid, c),)
                choices = [v for v in choices if v[0] != oid and v[1] != c]
        return prefix

    def act(self, env):
        view = BetaView(env)
        state = view._last_state
        shop = self.shop
        jobs = visible_jobs(shop, state)
        if not jobs:
            return joint_action()
        base = self.initial
        intensity = base["surge"] * pressure(state, shop, base["window"])
        self.p = base | {
            "capacity": base["capacity"] * (1 + intensity),
            "travel": base["travel"] / (1 + intensity),
            "buffer": base["buffer"] / (1 + intensity),
        }
        self.counters["pressure_events"] += int(intensity > 0.15)
        ghosts = forecast(shop, state, self.p["forecast"], self.p["window"])
        layout = shop.current_layout(state)
        moves = ()
        if view.candidates().reconfigure_feasible:
            moves, layout = self.layouts(view, layout, jobs, ghosts)
        self.counters["moves"] += len(moves)
        self.counters["replacements"] += sum(int(t < 0) for _, _, t in moves)
        return joint_action(moves, self.dispatch(state, layout, jobs, ghosts))
