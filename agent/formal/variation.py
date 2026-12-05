"""Compile proposed edits into executable offspring for each representation."""

from copy import deepcopy

from agent.design.framework_edits import compile_pair
from agent.design.programs import EDGE
from agent.paper.evolution_policy import SEED, Expression
from agent.paper.storage import json_digest

from .simulation import descriptor

PARAMETERS = {
    "width",
    "margin",
    "arrivals",
    "starts",
    "buffer",
    "flow",
    "wait",
    "ensemble",
    "swaps",
}
STRUCTURE = {"family", "generators", "pairs", "gate", "layout", "dispatch", "order"}


def compile_edit(task, item, catalog, representation, *, u_only=False):
    idea = item.get("idea")
    if not isinstance(idea, str) or not 1 <= len(idea.strip()) <= 400:
        raise ValueError("Expected an idea of at most 400 characters")
    op = task["operator"]
    parent = catalog[task["parent"]]["descriptor"]["evolved"]
    donor = catalog[task["donor"]]["descriptor"]["evolved"] if task["donor"] else None
    if representation == "edge-priority":
        if set(item) != {"slot", "idea", "priority"}:
            raise ValueError("Edge priority edits require slot, idea and priority")
        expression = Expression(item["priority"], EDGE)
        for value in (0.0, -1.0, 1.0, 50.0):
            expression(*([value] * len(EDGE)))
        return {"program": {"moves": deepcopy(SEED), "priority": expression.source}}

    paired = representation == "paired-program"
    expected = {"slot", "idea", "changes"} | ({"condition"} if paired else set())
    if op == "crossover":
        expected.add("copy")
    if set(item) != expected or not isinstance(item["changes"], dict):
        raise ValueError("Unexpected planner edit fields for this slot")
    if op == "parameters" and not set(item["changes"]) <= PARAMETERS:
        raise ValueError("Parameter edits can change only numeric parameter fields")
    if op == "structure" and not set(item["changes"]) & STRUCTURE:
        raise ValueError("Structural edits must change at least one structural field")
    operator = {
        "parameters": "local",
        "structure": "rewrite",
        "explore": "rewrite",
    }.get(op, op)
    if u_only and not isinstance(item["condition"], str):
        raise ValueError("Expected a condition string for the proposal audit")
    compiled = {
        **item,
        "condition": item["condition"] if paired and not u_only else "1",
    }
    if u_only:
        return {
            "u": compile_pair(
                parent, donor, compiled, operator, unconditional_only=True
            )
        }
    u, h = compile_pair(parent, donor, compiled, operator)
    return {"u": u, "h": h} if paired else {"program": u}


def collect_edits(
    reply,
    slots,
    catalog,
    representation,
    edits,
    candidates,
    failures,
    source,
    *,
    u_only=False,
):
    items = reply.get("edits")
    if not isinstance(items, list):
        items = []
    wanted = {task["slot"]: task for task in slots}
    present = {}
    duplicate_slots = set()
    for item in items:
        slot = item.get("slot") if isinstance(item, dict) else None
        if type(slot) is int and slot in wanted:
            if slot in present:
                duplicate_slots.add(slot)
            present[slot] = item
    for slot, task in wanted.items():
        item = present.get(slot)
        if item is None or slot in duplicate_slots:
            failures[slot] = (
                "Slot missing" if item is None else "Slot occurs more than once"
            )
            continue
        if item == {"slot": slot, "skip": True}:
            edits[slot] = {**task, "source": source, "skipped": True, "versions": {}}
            continue
        try:
            programs = compile_edit(task, item, catalog, representation, u_only=u_only)
            descriptions = {
                version: descriptor(body) for version, body in programs.items()
            }
            versions = {version: json_digest(d) for version, d in descriptions.items()}
            if len(set(versions.values())) != len(descriptions):
                raise ValueError("The edit compiled to duplicate program variants")
            main_key = (
                versions["u"] if u_only else versions.get("h", versions.get("program"))
            )
            if main_key in catalog or main_key in candidates:
                raise ValueError("The principal variant duplicates an existing program")
        except (
            ValueError,
            TypeError,
            KeyError,
            ArithmeticError,
            RecursionError,
        ) as exc:
            failures[slot] = str(exc)[:230]
            continue
        edits[slot] = {
            **task,
            "source": source,
            "idea": item["idea"],
            "versions": versions,
        }
        if u_only:
            edits[slot]["condition_audit"] = item["condition"]
        candidates.update((versions[version], d) for version, d in descriptions.items())
