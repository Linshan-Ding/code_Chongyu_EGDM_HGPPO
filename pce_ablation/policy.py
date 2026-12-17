"""Isolated interventions on the locked policy and simulator."""

from types import FunctionType

from pce2 import engine
from pce2.fairness import replacements
from pce2.policy import Responsive
from pce_current.policy import MainPolicy, validate
from rhca.episode import instance

EDITS = {
    "A0": {},
    "A1": {"forecast": 0},
    "A2": {"surge": 0.0},
    "A3": {"capacity": 0.0},
    "A4": {},
    "A5": {},  # The search supplies a separate parameter vector.
}
VARIANTS = tuple(arm for arm in EDITS if arm != "A0")


def bind(function, **dependencies):
    """Use the original function body with private bindings, even across threads."""
    return FunctionType(
        function.__code__,
        function.__globals__ | dependencies,
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )


def no_rollout(shop, state, layouts, *args, **kwargs):
    # No time simulation. Layouts retain clearance and travel costs.
    # Equal dispatch scores choose the first feasible start in the ATC order.
    return [(0.0, 0.0)] * len(layouts)


class NoLookahead(MainPolicy):
    layouts = bind(Responsive.layouts, backlog_outcomes=no_rollout)
    dispatch = bind(Responsive.dispatch, backlog_outcomes=no_rollout)


POLICIES = {a: NoLookahead if a == "A4" else MainPolicy for a in EDITS}
RUN = {a: bind(engine.run, Responsive=p) for a, p in POLICIES.items()}


def settings(arm, parent):
    validate(parent)
    return parent | EDITS[arm]


def causal(arm, parent, spec):
    check = bind(engine.causal, Responsive=POLICIES[arm])
    return check((spec, {"r2": settings(arm, parent)}))


def simulate(arm, parent, spec):
    result = RUN[arm](spec, settings(arm, parent))
    row = result["row"]
    case, digest = instance(spec)
    counts = replacements(
        (case.initial_worker_cell, case.initial_robot_cell), result["actions"]
    )
    engine.require(
        row["data_hash"] == digest
        and row["events"] == len(result["actions"])
        and not any(counts[k] for k in ("worker", "robot", "detachments"))
        and not row["deferred"]
        and not row["replacements"],
        "Action audit failed",
    )
    return result
