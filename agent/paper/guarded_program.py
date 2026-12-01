"""An executable decision tree of complete policies, using only the current observation."""

from collections import Counter
from statistics import mean

from .evolution_policy import GENERATORS, Program, ProgramPolicy
from .storage import json_digest

THRESHOLDS = {
    "backlog": [1, 2, 3, 4, 6, 8],
    "queue": [0.15, 0.25, 0.5, 0.75, 1.0],
    "late": [0.1, 0.25, 0.5, 0.75],
    "urgent": [0.1, 0.25, 0.5, 0.75],
    "concentration": [0.35, 0.5, 0.65, 0.8],
    "transit": [0.1, 0.25, 0.5],
}
COEFFICIENTS = [-1, -0.5, -0.25, -0.1, -0.05, 0, 0.05, 0.1, 0.25, 0.5, 1]
LAYOUT_TERMS = ["z", "flow", "clear", "bottle", "travel", "moves", "keep"]
PRIORITY_TERMS = [
    "atc",
    "wspt",
    "log1p(max(0,tail/p))",
    "min(2,max(0,-slack))",
    "relp",
    "log1p(p)",
]
GATES = ["1", "q-0.15", "n-1", "late+q-0.25", "1-transit", "q+late-0.5"]
MARGINS = [0, 0.015, 0.03, 0.05, 0.1, 0.2]
WIDTHS = [0, 2, 3, 4, 6, 8]


def condition(value):
    if not isinstance(value, dict) or set(value) != {"feature", "op", "threshold"}:
        raise ValueError("A condition needs feature, op and threshold")
    name, op, threshold = value["feature"], value["op"], value["threshold"]
    if (
        name not in THRESHOLDS
        or op not in ["ge", "lt"]
        or type(threshold) not in (int, float)
        or threshold not in THRESHOLDS[name]
    ):
        raise ValueError("Condition outside the public grammar")
    return {"feature": name, "op": op, "threshold": threshold}


def tree(body, depth=0):
    if "when" not in body:
        return Program(body).data
    if depth >= 3 or set(body) != {"when", "then", "else"}:
        raise ValueError("Invalid policy branch or nesting depth")
    test = condition(body["when"])
    yes, no = tree(body["then"], depth + 1), tree(body["else"], depth + 1)
    return yes if yes == no else {"when": test, "then": yes, "else": no}


def complexity(body):
    if "when" in body:
        return 1 + complexity(body["then"]) + complexity(body["else"])
    return (
        len(body["generators"])
        + body["width"]
        + int(body["pairs"])
        + sum(v != 0 for v in body.get("projection", {}).values())
        + sum(len(body[k]) for k in ("layout", "dispatch", "gate"))
    )


def polynomial(weights, terms):
    if (
        not isinstance(weights, list)
        or len(weights) != len(terms)
        or any(type(v) not in (int, float) or v not in COEFFICIENTS for v in weights)
    ):
        raise ValueError("Incorrect coefficient vector")
    return (
        " + ".join(
            f"({v:g})*{term}" for v, term in zip(weights, terms, strict=True) if v
        )
        or "0"
    )


def change(body, patch):
    if (
        not isinstance(patch, dict)
        or not patch
        or set(patch)
        - {"generators", "neighbors", "layout", "dispatch", "gate", "margin"}
    ):
        raise ValueError("Use at least one registered modification")
    if "when" in body:
        return tree(
            {
                "when": body["when"],
                "then": change(body["then"], patch),
                "else": change(body["else"], patch),
            }
        )
    leaf = dict(body)
    if "generators" in patch:
        gens = patch["generators"]
        if (
            not isinstance(gens, list)
            or not gens
            or len(set(gens)) != len(gens)
            or any(x not in GENERATORS[:-1] for x in gens)
        ):
            raise ValueError(
                "Invalid ordered forecast generators (neighbors has a dedicated field)"
            )
        leaf["generators"] = list(gens) + (["neighbors"] if leaf["width"] else [])
    if "neighbors" in patch:
        width, pairs = patch["neighbors"]
        if (
            type(width) != int
            or width not in WIDTHS
            or type(pairs) != bool
            or (width == 0 and pairs)
        ):
            raise ValueError("Invalid neighbors value")
        leaf.update(
            width=width,
            pairs=pairs,
            generators=[x for x in leaf["generators"] if x != "neighbors"]
            + (["neighbors"] if width else []),
        )
    for key, terms in [("layout", LAYOUT_TERMS), ("dispatch", PRIORITY_TERMS)]:
        if key in patch:
            leaf[key] = polynomial(patch[key], terms)
    for key, allowed in [("gate", GATES), ("margin", MARGINS)]:
        if key in patch:
            if patch[key] not in allowed:
                raise ValueError(f"Unknown {key}")
            leaf[key] = patch[key]
    return Program(leaf).data


def make_pair(parent, guard, patch):
    always = change(parent, patch)
    conditional = tree({"when": condition(guard), "then": always, "else": parent})
    if parent == always or always == conditional:
        raise ValueError("Edit does not change the inherited complete program")
    return always, conditional


def visible_features(state, horizon):
    active = [j for j in state.orders if not j.completed]
    ready = Counter(o.stage for o in state.operations if o.status.value == "READY")
    return {
        "backlog": len(active),
        "queue": sum(ready.values()) / len(state.cells),
        "late": mean(j.due_date < state.time for j in active) if active else 0.0,
        "urgent": mean(j.due_date - state.time <= horizon for j in active) if active else 0.0,
        "concentration": max(ready.values(), default=0) / max(1, sum(ready.values())),
        "transit": mean(r.relocation_target is not None for r in (*state.workers, *state.robots)),
    }


class GuardPolicy:
    def __init__(self, body, options):
        self.body = tree(body)
        self.leaves = {}

        def compile_node(node):
            if "when" not in node:
                key = json_digest(node)
                if key not in self.leaves:
                    self.leaves[key] = ProgramPolicy(node, options)
                return self.leaves[key]
            return (
                condition(node["when"]),
                compile_node(node["then"]),
                compile_node(node["else"]),
            )

        self.root = compile_node(self.body)

    def reset(self, env):
        for policy in self.leaves.values():
            policy.reset(env)
        self.shop = next(iter(self.leaves.values())).shop

    def act(self, env):
        values = visible_features(env._last_state, self.shop.horizon)
        node = self.root
        while isinstance(node, tuple):
            test, yes, no = node
            ge = values[test["feature"]] >= test["threshold"]
            node = yes if ge == (test["op"] == "ge") else no
        return node.act(env)


def random_design(rng, parent):
    proposals = []
    while len(proposals) < 2:
        feature = rng.choice(list(THRESHOLDS))
        guard = {
            "feature": feature,
            "op": rng.choice(["ge", "lt"]),
            "threshold": rng.choice(THRESHOLDS[feature]),
        }

        def vector(terms):
            return [
                rng.choice(COEFFICIENTS) if rng.random() < 0.5 else 0 for _ in terms
            ]

        width = rng.choice(WIDTHS)
        fields = {
            "generators": rng.sample(
                list(GENERATORS[:-1]), rng.randint(1, len(GENERATORS) - 1)
            ),
            "neighbors": [width, bool(width and rng.getrandbits(1))],
            "layout": vector(LAYOUT_TERMS),
            "dispatch": vector(PRIORITY_TERMS),
            "gate": rng.choice(GATES),
            "margin": rng.choice(MARGINS),
        }
        patch = {
            k: fields[k] for k in rng.sample(list(fields), rng.randint(1, len(fields)))
        }
        try:
            pair = make_pair(parent, guard, patch)
        except ValueError:
            continue
        if any(
            make_pair(parent, x["condition"], x["patch"])[0] == pair[0]
            for x in proposals
        ):
            continue
        proposals.append({"condition": guard, "patch": patch})
    return proposals
