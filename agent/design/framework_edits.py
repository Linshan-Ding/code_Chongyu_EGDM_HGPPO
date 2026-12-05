"""Typed inner program edits and content-addressed official DeepSeek receipts."""

from copy import deepcopy

from agent.paper.evolution_policy import FORECASTS, SEED, Expression, Program

from .calendar_planner import ORDER
from .programs import OBS, sites

DEFAULT = {
    "family": "projection",
    "generators": SEED["generators"],
    "width": 0,
    "pairs": False,
    "gate": "1",
    "layout": "z",
    "margin": 0.05,
    "dispatch": "atc",
    "arrivals": 0,
    "starts": 0,
    "buffer": 0.0,
    "flow": 0.05,
    "order": "due",
    "wait": 0.0,
    "ensemble": 2,
    "swaps": 1,
}
OPS = ("local", "crossover", "rewrite", "transfer")


def decode_leaf(body):
    if "calendar" in body:
        return dict(DEFAULT) | body["base"] | body["calendar"] | {"family": "calendar"}
    if "generators" not in body:
        raise ValueError("Unsupported inner leaf")
    return {
        **DEFAULT,
        **{k: v for k, v in body.items() if k != "projection"},
        **body.get("projection", {}),
    }


def compile_leaf(gene):
    if set(gene) != set(DEFAULT):
        raise ValueError("Unexpected program field")
    width = gene["width"]
    gens = gene["generators"]
    if (
        not isinstance(gens, list)
        or not gens
        or any(g not in (*FORECASTS, "urgent", "visible", "neighbors") for g in gens)
    ):
        raise ValueError("Invalid layout generators")
    base = {k: gene[k] for k in SEED}
    base["generators"] = list(dict.fromkeys(g for g in gens if g != "neighbors")) + (
        ["neighbors"] if width else []
    )
    if gene["family"] == "projection":
        proj = {k: gene[k] for k in ("arrivals", "starts", "buffer")}
        return Program(dict(base, projection=proj)).data
    if gene["family"] != "calendar":
        raise ValueError("Unknown scheduling engine")
    base = Program(base).data
    fields = {
        k: gene[k]
        for k in ("arrivals", "buffer", "flow", "order", "wait", "ensemble", "swaps")
    }
    for k, options in (
        ("arrivals", range(4)),
        ("ensemble", range(1, 4)),
        ("swaps", range(5)),
    ):
        if type(fields[k]) is not int or fields[k] not in options:
            raise ValueError("Invalid bounded calendar setting: " + k)
    for k in ("buffer", "flow", "wait"):
        if type(fields[k]) not in (int, float) or not 0 <= fields[k] <= 1:
            raise ValueError("Invalid calendar weight: " + k)
    fields["order"] = Expression(fields["order"], ORDER).source
    return {"calendar": fields, "base": base}


def active_leaf(parent):
    # Subsequent edits operate on the current positive branch, preserving fallbacks.
    return next(sites(parent))


def compile_pair(
    parent,
    donor,
    item,
    operator,
    *,
    whole_crossover=False,
    action_mode=None,
    refinement=False,
    typed=False,
    unconditional_only=False,
):
    if typed:
        from .framework_syntax import ROUTE, condition, formula

        item = dict(item)
        allow = {"slot", "idea", "changes", "condition"}
        if operator == "crossover":
            allow.add("copy")
            if whole_crossover and item.get("copy") == "policy":
                allow.add("route_when")
        if refinement:
            allow.add("refinement")
        elif action_mode in ("forecast", "hybrid"):
            allow.add("forecast_guard")
        if unknown := item.keys() - allow:
            raise ValueError(
                "Unexpected root fields for this slot: " + ", ".join(sorted(unknown))
            )
        for field, names in (("condition", OBS), ("route_when", ROUTE)):
            if field in item:
                item[field] = condition(item[field], names, field)
    if refinement:
        from .action_guard import count_guards, refinement_settings

        if (
            item.get("changes", {})
            or count_guards(parent)
            or 2 * len(list(sites(parent))) > 12
        ):
            raise ValueError(
                "Action refinement needs the unchanged eligible anchor program"
            )
        rule = refinement_settings(item["refinement"])
        u = {"refine_action": rule, "anchor": parent}
        return u, {
            "switch": Expression(item["condition"], OBS).source,
            "then": u,
            "else": parent,
        }
    path, leaf = active_leaf(parent)
    old = decode_leaf(leaf)
    changes = item["changes"]
    if not isinstance(changes, dict) or changes.keys() - DEFAULT.keys():
        raise ValueError("Unknown edit fields")
    if operator == "crossover" and donor is not None:
        other = decode_leaf(active_leaf(donor)[1])
        block = item.get("copy", "dispatch")
        if whole_crossover and block == "policy":
            from .action_guard import count_guards

            if changes or donor == parent:
                raise ValueError(
                    "Whole-policy crossover requires distinct parents and empty changes"
                )
            if sum(1 for _ in sites(donor)) + sum(1 for _ in sites(parent)) > 12:
                raise ValueError(
                    "Complete parents exceed the routing program's size limit"
                )
            if count_guards(parent) + count_guards(donor) > 1:
                raise ValueError("Only one action forecast is allowed per program")
            route = Expression(
                item["route_when"], (*OBS, "travel_scale", "busy_share")
            ).source
            return donor, {"route_when": route, "then": donor, "else": parent}
        fields = {
            "dispatch": ("dispatch", "starts"),
            "migration": ("generators", "width", "pairs", "gate", "layout", "margin"),
            "prediction": ("arrivals", "buffer"),
        }.get(block)
        if fields is None:
            raise ValueError("Invalid crossover block")
        old.update({k: other[k] for k in fields})
    if operator == "local" and changes.get("family", old["family"]) != old["family"]:
        raise ValueError("Local edit cannot switch the planning algorithm")
    if typed:
        changes = {k: formula(k, value, old[k]) for k, value in changes.items()}
    leaf_new = compile_leaf({**old, **changes})
    if leaf_new == leaf:
        raise ValueError("Unchanged leaf")
    child = leaf_new
    if path and operator != "rewrite":
        child = deepcopy(parent)
        node = child
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = leaf_new
    if unconditional_only:
        # The paired study's U-only arm never constructs or validates a guard.
        return child
    # Avoid deeply nested duplicate trees while preserving P as the exact fallback.
    if sum(1 for _ in sites(child)) + sum(1 for _ in sites(parent)) > 12:
        child = leaf_new
    if sum(1 for _ in sites(parent)) >= 12:
        raise ValueError("Parent has exhausted the program size budget")
    if action_mode in ("forecast", "hybrid"):
        from .action_guard import count_guards, settings

        if count_guards(parent) + count_guards(child):
            raise ValueError("The current program already contains an action forecast")
        h = {
            "forecast_guard": settings(item.get("forecast_guard")),
            "then": child,
            "else": parent,
        }
        if action_mode == "hybrid":
            h["state_condition"] = Expression(item["condition"], OBS).source
        return child, h
    condition = Expression(item["condition"], OBS).source
    if action_mode is not None:
        from .action_guard import count_guards

        if count_guards(parent) and count_guards(child):
            # Hoist the inherited action forecast out of a state switch. The
            # switched leaf exactly recovers U or P for this observable state.
            h = deepcopy(parent)
            node = h
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = {"switch": condition, "then": leaf_new, "else": leaf}
            if sum(1 for _ in sites(h)) > 12:
                raise ValueError("Inherited action forecast exceeds the leaf budget")
            return child, h
    return child, {"switch": condition, "then": child, "else": parent}
