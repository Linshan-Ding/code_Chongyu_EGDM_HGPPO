"""Typed formula and condition validation in the scheduling program grammar."""

from math import isfinite

from agent.paper.evolution_policy import DISPATCH, GATE, LAYOUT

from .calendar_planner import ORDER
from .programs import OBS

SCOPES = {"gate": GATE, "layout": LAYOUT, "dispatch": DISPATCH, "order": ORDER}
ROUTE = (*OBS, "travel_scale", "busy_share")


def number(x):
    if type(x) not in (int, float) or abs(x) > 100 or not isfinite(x):
        raise ValueError(
            "Coefficient or threshold must be finite and within [-100,100]"
        )
    return repr(x)


def formula(field, value, inherited):
    if not isinstance(value, dict):
        return value
    if (
        field not in SCOPES
        or set(value) != {"base", "add"}
        or value["base"] not in ("inherit", "zero")
    ):
        raise ValueError(f"{field}: expected a base and additive terms")
    terms = value["add"]
    if not isinstance(terms, list) or not 1 <= len(terms) <= 3:
        raise ValueError(f"{field}: expected one to three additive terms")
    parts = [f"({inherited})" if value["base"] == "inherit" else "0"]
    for term in terms:
        if not isinstance(term, list) or len(term) != 2 or term[0] not in SCOPES[field]:
            raise ValueError(f"{field}: invalid term or variable")
        parts.append(f"({number(term[1])})*{term[0]}")
    return "+".join(parts)


def condition(value, names, field):
    if not isinstance(value, list):
        return value
    if not 1 <= len(value) <= 2:
        raise ValueError(f"{field}: expected one or two observable tests")
    tests = []
    for t in value:
        if (
            not isinstance(t, list)
            or len(t) != 3
            or t[0] not in names
            or t[1] not in ("lt", "gt")
        ):
            raise ValueError(f"{field}: invalid variable or relation")
        cut = number(t[2])
        tests.append(f"({t[0]}-({cut}))" if t[1] == "gt" else f"(({cut})-{t[0]})")
    return tests[0] if len(tests) == 1 else f"min({tests[0]},{tests[1]})"
