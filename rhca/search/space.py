"""The typed design space: lenient reading of whole programs and random edits.

``read_program`` turns a program written by a language model into canonical
form. ``random_edit`` and ``random_program`` draw from the same typed space
that the language model uses; they drive the random-edit baseline and the
offline stub responders.
"""

from rhca.dsl.canonical import canonical
from rhca.dsl.edits import BLOCKS, compile_leaf, decode_leaf
from rhca.dsl.features import DYNAMIC, OBS
from rhca.dsl.program import DISPATCH, FORECASTS, GATE, LAYOUT, SEED, sites
from rhca.dsl.projection import DEFAULT as PROJECTION
from rhca.dsl.projection import VALUES as PROJECTION_VALUES

COEFFICIENTS = (-4.0, -2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0, 4.0)
MARGINS = (0.0, 0.02, 0.05, 0.1, 0.2)
SCOPES = {"gate": GATE, "layout": LAYOUT, "dispatch": DISPATCH}
# Plausible thresholds when no measured quantiles are available.
DEFAULT_CUTS = {
    "allowance": (1.6, 1.9, 2.2), "initial_slowdown": (1.1, 1.3, 1.6),
    "route_spread": (1.2, 1.5, 1.8), "stages": (5.0, 7.0),
    "backlog": (3.0, 8.0, 15.0), "queue": (0.3, 0.8, 1.5), "late": (0.05, 0.2, 0.4),
    "urgent": (0.2, 0.4, 0.6), "concentration": (0.4, 0.6, 0.8), "transit": (0.05, 0.15, 0.3),
}


def read_program(value):
    """Canonical form of a program as written by a language model.

    Leaves may omit ``neighbors`` (it follows ``width``) and the projection.
    Raises ``ValueError`` with a message that can be returned to the writer.
    """

    def walk(node, level):
        if not isinstance(node, dict):
            raise ValueError("a program is a JSON object: a leaf or a switch node")
        if "switch" in node:
            if set(node) != {"switch", "then", "else"}:
                raise ValueError("a switch node has exactly the fields switch, then and else")
            if level > 12:
                raise ValueError("program exceeds the nesting limit of 12 switches")
            return {"switch": node["switch"], "then": walk(node["then"], level + 1),
                    "else": walk(node["else"], level + 1)}
        unknown = set(node) - set(SEED) - {"projection"}
        missing = set(SEED) - set(node)
        if unknown or missing:
            raise ValueError(
                "a leaf has the fields " + ", ".join(SEED) + " and optionally projection"
                + (f"; unknown: {', '.join(sorted(map(str, unknown)))}" if unknown else "")
                + (f"; missing: {', '.join(sorted(missing))}" if missing else "")
            )
        projection = node.get("projection", {})
        if not isinstance(projection, dict) or set(projection) - set(PROJECTION):
            raise ValueError("projection may set only arrivals, starts and buffer")
        return compile_leaf({**{k: node[k] for k in SEED}, **PROJECTION, **projection})

    return canonical(walk(value, 0))


def leaves_of(program):
    """Flat field dictionaries of the leaves of a program, in ``sites`` order."""
    return [decode_leaf(leaf) for _, leaf in sites(program)]


def cuts_from(evidence):
    """Thresholds per state feature from an evidence packet, or the defaults."""
    cuts = dict(DEFAULT_CUTS)
    for name, block in (evidence or {}).get("state_features", {}).items():
        values = sorted(set(block["quantiles"].values()))
        if values:
            cuts[name] = tuple(values)
    for name, block in (evidence or {}).get("case_features", {}).items():
        values = sorted({block["min"], block["median"], block["max"]})
        if len(values) > 1:
            cuts[name] = tuple((a + b) / 2 for a, b in zip(values, values[1:]))
    return cuts


def random_formula(rng, field):
    terms = rng.sample(SCOPES[field], rng.randint(1, min(3, len(SCOPES[field]))))
    return {"base": rng.choice(("inherit", "inherit", "zero")),
            "add": [[name, rng.choice(COEFFICIENTS)] for name in terms]}


def random_condition(rng, cuts=None):
    cuts = cuts or DEFAULT_CUTS
    names = rng.sample(DYNAMIC if rng.random() < 0.8 else OBS, rng.randint(1, 2))
    return [[name, rng.choice(("gt", "lt")), float(rng.choice(cuts[name]))] for name in names]


def random_changes(rng, fields):
    """One or two changed fields of a leaf with new values."""
    changes = {}
    for name in rng.sample(("generators", "width", "margin", "gate", "layout", "dispatch",
                            "arrivals", "starts", "buffer"), rng.randint(1, 2)):
        if name == "generators":
            pool = [*FORECASTS, "visible", "urgent"]
            changes[name] = rng.sample(pool, rng.randint(1, 4))
        elif name == "width":
            changes[name] = rng.choice([w for w in range(0, 7) if w != fields["width"]])
            changes["pairs"] = bool(changes[name] >= 2 and rng.random() < 0.3)
        elif name == "margin":
            changes[name] = rng.choice([m for m in MARGINS if m != fields["margin"]])
        elif name in SCOPES:
            changes[name] = random_formula(rng, name)
        else:
            changes[name] = rng.choice([v for v in PROJECTION_VALUES[name] if v != fields[name]])
    if "width" not in changes and fields["pairs"] and fields["width"] < 2:
        changes["pairs"] = False
    return changes


def random_edit(rng, slot, incumbent, donors=(), cuts=None, *, conditional=True):
    """A random typed edit for a design slot ({"slot", "operator"})."""
    leaves = leaves_of(incumbent)
    target = rng.randrange(len(leaves))
    edit = {"slot": slot["slot"], "target": target,
            "changes": random_changes(rng, leaves[target]), "idea": "random typed edit"}
    if slot["operator"] == "crossover" and donors:
        donor = rng.randrange(len(donors))
        edit.update(donor=donor, copy=rng.choice(tuple(BLOCKS)),
                    donor_leaf=rng.randrange(len(leaves_of(donors[donor]))))
        if rng.random() < 0.5:
            edit["changes"] = {}
    if conditional:
        edit["condition"] = random_condition(rng, cuts)
    return edit


def random_leaf(rng, base=None):
    """A random valid leaf near ``base`` (default: the public starting program)."""
    fields = decode_leaf(base or SEED)
    for _ in range(20):
        trial = dict(fields)
        for name, value in random_changes(rng, fields).items():
            if isinstance(value, dict):
                inherited = trial[name]
                parts = [f"({inherited})" if value["base"] == "inherit" else "0"]
                parts += [f"({coefficient!r})*{variable}" for variable, coefficient in value["add"]]
                value = "+".join(parts)
            trial[name] = value
        try:
            return compile_leaf(trial)
        except ValueError:
            continue
    return compile_leaf(fields)


def random_program(rng, base=None, cuts=None):
    """A random valid program: a leaf, or one switch over two leaves."""
    leaf = random_leaf(rng, base)
    if rng.random() < 0.5:
        return canonical(leaf)
    cuts = cuts or DEFAULT_CUTS
    name = rng.choice(DYNAMIC)
    cut = float(rng.choice(cuts[name]))
    return canonical({"switch": f"{name}-({cut!r})", "then": leaf, "else": random_leaf(rng, base)})
