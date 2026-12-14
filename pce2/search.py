"""Registered, model-only proposals with paired, configuration-balanced evaluation."""

import math
from statistics import fmean

from pce2.engine import require
from pce2.panels import METHOD
from pce2.policy import DEFAULT
from rhca.search.common import Run, cases_text, task_text
from rhca.util import immutable, json_digest

FOCI = ("overall", "shock", "stability")
ROUNDS = 3
SLOTS = 3
FIELDS = {
    "window": (3, 9),
    "forecast": (1, 4),
    "capacity": (0.05, 3.0),
    "flow": (0.01, 0.5),
    "buffer": (0.0, 0.35),
    "travel": (0.0, 0.4),
    "wait": (0.0, 2.5),
    "width": (6, 14),
    "urgency": (0.8, 4.0),
    "surge": (0.1, 1.5),
}
INTEGERS = ("window", "forecast", "width")
TASK = """
# Responsive scheduling policy
Design parameters for an event-based rolling-horizon controller. It ranks legal
single and paired resource moves by near and medium-term stage clearance. It
can replace one idle member of a team by a more efficient idle teammate in
the same action. It then simulates candidate layouts under ATC on visible work
and deterministic forecast orders. The objective in minutes is projected total
tardiness + flow * total remaining completion time + capacity * a mixture of peak
and average stage clearance + travel * relocation minutes. Reducing the price
wins. The best of up to eight feasible starts is compared using projected tardiness
plus .05 times flow time. All decisions use only released orders.

window (integer) compares adjacent product and release windows of this length.
forecast (integer) is the number of expected orders in a rollout. buffer shifts
projected deadlines earlier by a fraction of one route. width (integer) controls
the move shortlist. urgency is the ATC slack denominator multiplier. wait=0
disables deferral. Otherwise a lone operation may defer if a faster cell's
remaining delay times wait plus processing beats starting it now. surge scales
the response to detected mix changes, bursts and urgent queues. Under pressure
the controller increases its capacity penalty and discounts travel and the due
buffer by the same factor. All parameters persist across all cases.

Read the focus and measured development scores in minutes (lower is better).
Return exactly one JSON object with an edits array of THREE distinct proposals
{"edits":[{"slot":0,"changes":{"flow":0.15,"capacity":1.25}},...]}.
Number slots 0,1,2. Each independently modifies the parent. Only use numeric
parameters in the provided inclusive bounds. No executable code or extra text.
Make at least one conservative and one exploratory proposal. Aim for robust
performance on different sizes, demand changes, and deadlines. Do not identify
instances, products, labels or seeds in a solution.
"""


class Context(Run):
    def __init__(self, folder, model, ev, cases, budget, seed, settings):
        self.directory = folder
        self.client = model
        self.evaluator = ev
        self.method = METHOD
        self.cases = cases
        self.budget = budget
        self.seed = seed
        self.settings = settings
        self.concurrency = len(FOCI)
        self.calls = self.tokens = 0
        self.charges = []
        self.trajectory = []
        self.system_prefix = (
            task_text().split("# Program language")[0].strip()
            + "\n"
            + cases_text(cases["development"] + cases["validation"])
        )
        self.identity = immutable(
            folder / "run.json",
            {
                "method": METHOD,
                "client": model.identity(),
                "settings": settings,
                "budget": budget,
                "seed": seed,
                "cases": {k: json_digest(v) for k, v in cases.items()},
                "prefix": json_digest(self.system_prefix),
            },
        )


def propose(parent, reply):
    accepted = {}
    errors = []
    items = reply.get("edits", [])
    if not isinstance(items, list):
        return {}, ["edits must be an array"]
    for item in items:
        try:
            require(isinstance(item, dict), "Invalid proposal")
            i = item.get("slot")
            require(
                type(i) is int and 0 <= i < SLOTS and i not in accepted,
                "Invalid or duplicate slot",
            )
            edits = item.get("changes")
            require(
                isinstance(edits, dict) and edits and set(edits) <= set(FIELDS),
                "Invalid fields",
            )
            q = parent.copy()
            for k, v in edits.items():
                lo, hi = FIELDS[k]
                require(
                    type(v) in (int, float) and lo <= v <= hi and math.isfinite(v),
                    f"Invalid {k}",
                )
                if k in INTEGERS:
                    require(int(v) == v, f"{k} requires integer")
                    q[k] = int(v)
                else:
                    q[k] = float(v)
            require(
                q != parent and q["replace"] is True, "Not a distinct live proposal"
            )
            accepted[i] = q
        except (ValueError, TypeError) as exc:
            errors.append(str(exc))
    return accepted, errors


def metrics(values, cases, baseline):
    def subset(key, value):
        return fmean(
            z
            for z, c in zip(values, cases, strict=True)
            if c["parameters"][key] == value
        )

    excess = [max(0.0, a - b) for a, b in zip(values, baseline, strict=True)]
    return {
        "overall": fmean(values),
        "shock": subset("scenario", "D4"),
        "steady": subset("scenario", "D1"),
        "mix": subset("scenario", "D3"),
        "high_load": subset("load_ratio", 1.2),
        **{k: subset("scale", k) for k in ("S", "M", "L")},
        "excess": fmean(excess),
    }


def score(m):
    return (
        0.5 * m["overall"]
        + 0.30 * m["shock"]
        + 0.2 * m["high_load"]
        + 0.15 * m["excess"]
    )


def fit(ctx):
    ev = ctx.evaluator
    dev, val = ctx.cases["development"], ctx.cases["validation"]
    base = ev.key(DEFAULT)
    ev.measure([base], dev + val)
    anchor = ev.values(base, dev)
    archive = {base: metrics(anchor, dev, anchor)}
    origins = {}
    ctx.record(
        "initial", {"default": DEFAULT, "dev": anchor, "val": ev.values(base, val)}
    )
    for generation in range(ROUNDS):
        elite = sorted(archive, key=lambda pid: (score(archive[pid]), pid))
        objectives = [
            elite[0],
            min(elite, key=lambda pid: archive[pid]["shock"]),
            min(
                elite,
                key=lambda pid: archive[pid]["overall"] + 0.4 * archive[pid]["excess"],
            ),
        ]
        book = [
            {"settings": ev.registry[pid]["r2"], "minutes": archive[pid]}
            for pid in dict.fromkeys(elite[:3] + objectives)
        ]
        requests = []
        for focus, pid in zip(FOCI, objectives, strict=True):
            packet = {
                "focus": focus,
                "generation": generation,
                "parent": ev.registry[pid]["r2"],
                "observations": book,
                "bounds": FIELDS,
                "slot_count": SLOTS,
            }
            requests.append((f"g{generation}-{focus}", "designer", TASK, packet, 16384))
        replies = ctx.ask_many(requests)
        require(len(replies) == len(FOCI), "Incomplete live generation")
        submitted = []
        details = []
        for (reply, problem), parent, req in zip(
            replies, objectives, requests, strict=True
        ):
            parsed, errors = propose(ev.registry[parent]["r2"], reply)
            details.append(
                {
                    "request": req[0],
                    "problem": problem,
                    "valid": sorted(parsed),
                    "errors": errors,
                }
            )
            for slot in sorted(parsed):
                pid = ev.key(parsed[slot])
                if pid != base and pid not in origins:
                    submitted.append(pid)
                    origins[pid] = {"source": req[0], "parent": parent, "slot": slot}
        ev.measure(submitted, dev)
        for pid in submitted:
            archive[pid] = metrics(ev.values(pid, dev), dev, anchor)
        ctx.record(
            f"round-{generation}",
            {
                "requests": details,
                "new": {
                    p: {
                        "program": ev.registry[p],
                        "origin": origins[p],
                        "scores": archive[p],
                        "z": ev.values(p, dev),
                    }
                    for p in submitted
                },
                "usage": ctx.usage(),
            },
        )
        print("generation", generation, "new", len(submitted), ctx.usage(), flush=True)
    require(len(origins) >= 6, "Insufficient distinct DeepSeek candidates")
    ids = sorted(origins, key=lambda pid: (score(archive[pid]), pid))
    finalists = list(
        dict.fromkeys(
            ids[:9]
            + [
                min(ids, key=lambda pid: archive[pid][field])
                for field in ("overall", "shock", "S", "M", "L")
            ]
        )
    )
    ev.measure(finalists, val)
    valid = {
        pid: metrics(ev.values(pid, val), val, ev.values(base, val))
        for pid in finalists
    }
    scores = {
        pid: 0.4 * score(archive[pid]) + 0.6 * score(valid[pid]) for pid in finalists
    }
    chosen = min(finalists, key=lambda p: (scores[p], p))
    ctx.record(
        "validation",
        {
            "rows": {p: ev.values(p, val) for p in finalists},
            "metrics": valid,
            "combined": scores,
            "chosen": chosen,
        },
    )
    return immutable(
        ctx.directory / "result.json",
        {
            "status": "complete",
            "method": METHOD,
            "settings": ctx.settings,
            "seed": ctx.seed,
            "budget": ctx.budget,
            "usage": ctx.usage(),
            "charges": ctx.charges,
            "model_candidates": len(origins),
            "finalists": len(finalists),
            "solver": chosen,
            "policy": ev.registry[chosen],
            "origin": origins[chosen],
            "validation": valid[chosen],
            "objective": scores[chosen],
        },
    )
