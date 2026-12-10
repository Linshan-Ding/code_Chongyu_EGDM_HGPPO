"""Typed program edits and their compilation into twin children.

An edit names a target leaf of the parent program, changes some of its
fields and carries a state condition:

    {"target": 0, "changes": {"dispatch": ..., "width": 4}, "condition": ..., "idea": "..."}

``compile_twins`` returns two children of the same edit:

  U  the unconditional child: the changed leaf replaces the target leaf;
  H  the conditional child: at the target leaf the changed leaf acts when the
     condition is positive and the parent's leaf acts otherwise.

H is written in local form (a switch at the target leaf). It takes the same
actions as the root form switch(condition, U, parent), because all switches
of one event read the same feature values, and it adds one leaf instead of a
copy of the whole parent.

Operators
  local      change fields of the target leaf
  crossover  first copy one block of fields from a leaf of a donor program,
             then apply the changes
  rewrite    U is the changed leaf alone (the whole parent is replaced);
             H is switch(condition, changed leaf, parent)
"""

from dataclasses import dataclass
from math import isfinite

from rhca.dsl.canonical import canonical, replace_at
from rhca.dsl.expression import Expression
from rhca.dsl.features import OBS
from rhca.dsl.program import DISPATCH, GATE, GENERATORS, LAYOUT, SEED, Program, sites, validate
from rhca.dsl.projection import DEFAULT as PROJECTION

FIELDS = (*SEED, *PROJECTION)
BLOCKS = {
    "dispatch": ("dispatch", "starts"),
    "migration": ("generators", "width", "pairs", "gate", "layout", "margin"),
    "prediction": ("arrivals", "buffer"),
}
OPERATORS = ("local", "crossover", "rewrite")
SCOPES = {"gate": GATE, "layout": LAYOUT, "dispatch": DISPATCH}


def decode_leaf(leaf):
    """Flat field dictionary of a leaf."""
    data = Program(leaf).data
    return {**{k: data[k] for k in SEED}, **PROJECTION, **data.get("projection", {})}


def compile_leaf(fields):
    """Normal-form leaf from a flat field dictionary.

    The ``neighbors`` generator follows ``width``: it is present exactly when
    the width is positive.
    """
    if set(fields) != set(FIELDS):
        raise ValueError("expected the leaf fields " + ", ".join(FIELDS))
    generators = fields["generators"]
    if (
        not isinstance(generators, list)
        or not generators
        or any(g not in GENERATORS for g in generators)
    ):
        raise ValueError("generators must be a list chosen from " + ", ".join(GENERATORS))
    leaf = {k: fields[k] for k in SEED}
    leaf["generators"] = list(dict.fromkeys(g for g in generators if g != "neighbors"))
    if fields["width"]:
        leaf["generators"].append("neighbors")
    if not leaf["generators"]:
        raise ValueError("a leaf needs at least one layout generator")
    leaf["projection"] = {k: fields[k] for k in PROJECTION}
    return Program(leaf).data


def number(value):
    if type(value) not in (int, float) or not isfinite(value) or abs(value) > 100:
        raise ValueError("a coefficient or threshold must be a finite number in [-100, 100]")
    return repr(value)


def formula(field, value, inherited):
    """Expression text from a typed formula, or the value itself if it is not typed.

    Typed form: {"base": "inherit" | "zero", "add": [[variable, coefficient], ...]}
    with one to three terms.
    """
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


def condition(value):
    """Normal-form condition from an expression or a typed list of tests.

    Typed form: one or two tests [feature, "lt" | "gt", threshold]; two tests
    are combined by "and". The condition holds where the expression is positive.
    """
    if isinstance(value, list):
        if not 1 <= len(value) <= 2:
            raise ValueError("condition: expected one or two tests")
        tests = []
        for test in value:
            if (
                not isinstance(test, list)
                or len(test) != 3
                or test[0] not in OBS
                or test[1] not in ("lt", "gt")
            ):
                raise ValueError("condition: invalid feature or relation")
            cut = number(test[2])
            tests.append(f"({test[0]}-({cut}))" if test[1] == "gt" else f"(({cut})-{test[0]})")
        value = tests[0] if len(tests) == 1 else f"min({tests[0]},{tests[1]})"
    test = Expression(value, OBS)
    if not test.variables:
        raise ValueError("condition: must read at least one observable feature")
    return test.source


@dataclass(frozen=True)
class Twins:
    """The two children of one edit, in canonical form, and the data that links them.

    ``parent`` and ``unconditional`` are the uncollapsed normal forms used by
    the equivalence tests; ``target`` is the index of the edited leaf in both
    (None for a rewrite, where the condition is read at every event).
    """

    u: dict
    h: dict | None
    parent: dict
    unconditional: dict
    conditional: dict | None
    target: int | None
    condition: str | None
    operator: str
    old_leaf: dict
    new_leaf: dict


def compile_twins(parent, edit, operator="local", *, donor=None, conditional=True):
    """Compile an edit of ``parent`` into its unconditional and conditional children.

    With ``conditional`` False no condition is read and ``h`` is None.
    Raises ``ValueError`` with a message that can be returned to the designer.
    """
    if operator not in OPERATORS:
        raise ValueError("operator must be one of " + ", ".join(OPERATORS))
    if not isinstance(edit, dict):
        raise ValueError("an edit is a JSON object")
    allowed = {"target", "changes", "idea"}
    if conditional:
        allowed.add("condition")
    if operator == "crossover":
        allowed |= {"copy", "donor_leaf"}
    if unknown := edit.keys() - allowed:
        raise ValueError("unexpected edit fields: " + ", ".join(sorted(map(str, unknown))))
    parent = validate(parent)
    leaves = list(sites(parent))
    target = edit.get("target", 0)
    if type(target) is not int or not 0 <= target < len(leaves):
        raise ValueError(f"target must be a leaf index from 0 to {len(leaves) - 1}")
    path, old_leaf = leaves[target]
    fields = decode_leaf(old_leaf)
    changes = edit.get("changes", {})
    if not isinstance(changes, dict) or changes.keys() - set(FIELDS):
        raise ValueError("changes may set only " + ", ".join(FIELDS))
    if operator == "crossover":
        if donor is None:
            raise ValueError("crossover needs a donor program")
        block = edit.get("copy")
        if block not in BLOCKS:
            raise ValueError("copy must be one of " + ", ".join(BLOCKS))
        donor_leaves = [leaf for _, leaf in sites(validate(donor))]
        index = edit.get("donor_leaf", 0)
        if type(index) is not int or not 0 <= index < len(donor_leaves):
            raise ValueError(f"donor_leaf must be a leaf index from 0 to {len(donor_leaves) - 1}")
        other = decode_leaf(donor_leaves[index])
        fields.update({k: other[k] for k in BLOCKS[block]})
    fields.update({k: formula(k, v, fields[k]) for k, v in changes.items()})
    new_leaf = compile_leaf(fields)
    if new_leaf == old_leaf:
        raise ValueError("the edit does not change the target leaf")
    rewrite = operator == "rewrite"
    unconditional = new_leaf if rewrite else replace_at(parent, path, new_leaf)
    u = canonical(unconditional)
    if u == canonical(parent):
        raise ValueError("the edit does not change the program")
    if not conditional:
        return Twins(u, None, parent, unconditional, None, None if rewrite else target,
                     None, operator, old_leaf, new_leaf)
    if "condition" not in edit:
        raise ValueError("the edit needs a condition")
    test = condition(edit["condition"])
    if rewrite:
        local = {"switch": test, "then": new_leaf, "else": parent}
    else:
        local = replace_at(parent, path, {"switch": test, "then": new_leaf, "else": old_leaf})
    # The size limits apply to the canonical conditional child.
    h = canonical(local)
    return Twins(u, h, parent, unconditional, local, None if rewrite else target,
                 test, operator, old_leaf, new_leaf)


def root_form(twins):
    """The conditional child written as switch(condition, U, parent)."""
    return {"switch": twins.condition, "then": twins.unconditional, "else": twins.parent}
