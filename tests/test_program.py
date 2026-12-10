"""Program validation, canonical form, simplification candidates and typed edits."""

import pytest

from rhca.dsl.canonical import canonical, complexity, program_id, removals
from rhca.dsl.edits import compile_leaf, compile_twins, decode_leaf, root_form
from rhca.dsl.expression import Expression
from rhca.dsl.program import MAX_DEPTH, MAX_LEAVES, SEED, sites, validate

OTHER = {**SEED, "dispatch": "wspt"}
THIRD = {**SEED, "margin": 0.2}


def switch(test, yes, no):
    return {"switch": test, "then": yes, "else": no}


def balanced(leaves, start=0):
    """A balanced tree of distinct leaves and distinct conditions."""
    if leaves == 1:
        return {**SEED, "margin": start / 100}
    half = leaves // 2
    return switch(f"backlog - {start + half}", balanced(half, start), balanced(leaves - half, start + half))


@pytest.mark.parametrize(
    "leaf",
    [
        {k: v for k, v in SEED.items() if k != "gate"},
        {**SEED, "extra": 1},
        {**SEED, "generators": []},
        {**SEED, "generators": ["forecast", "forecast"]},
        {**SEED, "generators": ["unknown"]},
        {**SEED, "width": 3},  # width without the neighbors generator
        {**SEED, "generators": ["forecast", "neighbors"], "width": 1, "pairs": True},
        {**SEED, "margin": 1.5},
        {**SEED, "dispatch": "atc + unknown"},
        {**SEED, "dispatch": "__import__('os')"},
        {**SEED, "dispatch": "atc ** 2"},
        {**SEED, "layout": "1000 * z"},
        {**SEED, "gate": "+".join(["n"] * 200)},
        {**SEED, "projection": {"starts": 3}},
        {**SEED, "projection": {"depth": 1}},
    ],
)
def test_invalid_leaves_are_rejected(leaf):
    with pytest.raises(ValueError):
        validate(leaf)


def test_invalid_trees_are_rejected():
    with pytest.raises(ValueError):
        validate({"switch": "backlog - 3", "then": SEED})
    with pytest.raises(ValueError):
        validate(switch("n - 3", SEED, OTHER))  # n is not an observable feature
    with pytest.raises(ValueError, match="leaves"):
        validate(switch("late - 0.5", balanced(MAX_LEAVES), SEED))
    chain = SEED
    for i in range(MAX_DEPTH + 1):
        chain = switch(f"backlog - {i}", OTHER, chain)
    with pytest.raises(ValueError, match="nesting"):
        validate(chain)
    assert validate(balanced(MAX_LEAVES))


def test_expression_arithmetic_is_guarded():
    assert Expression("1 / (queue - queue)", ("queue",))(3.0) == 1e6
    assert Expression("log1p(0 - 5)", ())() == 0.0
    assert Expression("max(abs(-2), min(3, 4))", ())() == 3.0
    assert Expression(" backlog-6 ", ("backlog",)).source == "backlog - 6"


def test_canonical_form_removes_structure_without_effect():
    assert canonical(switch("backlog - 6", SEED, SEED)) == validate(SEED)
    assert canonical(switch("2 - 1", SEED, OTHER)) == validate(SEED)
    assert canonical(switch("1 - 2", SEED, OTHER)) == validate(OTHER)
    nested = switch("backlog-6", switch("backlog - 6", SEED, OTHER), switch("backlog - 6", THIRD, OTHER))
    assert canonical(nested) == validate(switch("backlog - 6", SEED, OTHER))
    # A collapse below can make the branches of the switch above equal.
    assert canonical(switch("late - 0.5", switch("queue - 1", SEED, SEED), SEED)) == validate(SEED)
    kept = switch("late - 0.5", switch("queue - 1", SEED, OTHER), THIRD)
    assert canonical(kept) == validate(kept)
    assert canonical(canonical(nested)) == canonical(nested)
    assert program_id(nested) == program_id(switch("backlog - 6", SEED, OTHER))


def test_complexity_and_removals():
    tree = switch("late - 0.5", switch("queue - 1", SEED, OTHER), SEED)
    size = complexity(tree)
    assert (size["leaves"], size["distinct_leaves"], size["switches"], size["depth"]) == (3, 2, 2, 2)
    candidates = removals(tree)
    forms = [program for _, _, program in candidates]
    assert validate(SEED) in forms
    assert validate(switch("queue - 1", SEED, OTHER)) in forms
    assert validate(switch("late - 0.5", OTHER, SEED)) in forms
    assert len(forms) == len({program_id(f) for f in forms}) == 3
    assert removals(SEED) == []


def test_leaf_fields_round_trip_and_neighbors_follow_width():
    fields = decode_leaf(SEED)
    assert compile_leaf(fields) == validate(SEED)
    wide = compile_leaf({**fields, "width": 3})
    assert wide["generators"][-1] == "neighbors"
    assert "neighbors" not in compile_leaf({**decode_leaf(wide), "width": 0})["generators"]
    assert compile_leaf({**fields, "starts": 4})["projection"] == {"arrivals": 0, "starts": 4, "buffer": 0.0}


def test_local_edit_builds_both_children():
    parent = switch("late - 0.5", SEED, OTHER)
    twins = compile_twins(
        parent,
        {
            "target": 1,
            "changes": {"dispatch": {"base": "inherit", "add": [["slack", -0.5]]}, "width": 2},
            "condition": [["backlog", "gt", 6], ["queue", "lt", 2.5]],
            "idea": "prefer short slack when the queue is short",
        },
    )
    assert twins.condition == "min(backlog - 6, 2.5 - queue)"
    assert twins.new_leaf["dispatch"] == "wspt + -0.5 * slack"
    assert twins.u == validate(switch("late - 0.5", SEED, twins.new_leaf))
    assert twins.h == validate(
        switch("late - 0.5", SEED, switch(twins.condition, twins.new_leaf, OTHER))
    )
    assert len(list(sites(twins.h))) == len(list(sites(parent))) + 1
    assert root_form(twins) == switch(twins.condition, twins.unconditional, validate(parent))
    only_u = compile_twins(parent, {"target": 1, "changes": {"width": 2}}, conditional=False)
    assert only_u.h is None and only_u.u != validate(parent)


def test_crossover_and_rewrite():
    parent = switch("late - 0.5", SEED, OTHER)
    donor = switch("queue - 1", THIRD, {**SEED, "dispatch": "atc - relp", "projection": {"starts": 2}})
    twins = compile_twins(
        parent,
        {"target": 0, "copy": "dispatch", "donor_leaf": 1, "changes": {}, "condition": "urgent - 0.3"},
        "crossover",
        donor=donor,
    )
    assert twins.new_leaf["dispatch"] == "atc - relp" and twins.new_leaf["projection"]["starts"] == 2
    assert twins.new_leaf["margin"] == SEED["margin"]
    rewritten = compile_twins(parent, {"changes": {"margin": 0.3}, "condition": "urgent - 0.3"}, "rewrite")
    assert rewritten.u == rewritten.new_leaf and rewritten.target is None
    assert rewritten.h == validate(switch("urgent - 0.3", rewritten.new_leaf, parent))


@pytest.mark.parametrize(
    "edit, operator",
    [
        ({"changes": {}, "condition": "backlog - 3"}, "local"),  # no change
        ({"changes": {"margin": 0.05}, "condition": "backlog - 3"}, "local"),  # same value
        ({"changes": {"margin": 0.1}}, "local"),  # no condition
        ({"changes": {"margin": 0.1}, "condition": "3 - 2"}, "local"),  # constant condition
        ({"changes": {"margin": 0.1}, "condition": [["n", "gt", 1]]}, "local"),
        ({"changes": {"margin": 0.1}, "condition": [["backlog", "ge", 1]]}, "local"),
        ({"changes": {"margin": 0.1}, "condition": [["backlog", "gt", 1000]]}, "local"),
        ({"changes": {"speed": 1}, "condition": "backlog - 3"}, "local"),
        ({"target": 5, "changes": {"margin": 0.1}, "condition": "backlog - 3"}, "local"),
        ({"changes": {"margin": 0.1}, "condition": "backlog - 3", "copy": "dispatch"}, "local"),
        ({"changes": {"margin": 0.1}, "condition": "backlog - 3", "copy": "all"}, "crossover"),
        ({"changes": {"dispatch": {"base": "inherit", "add": [["z", 1]]}}, "condition": "backlog - 3"}, "local"),
        ({"changes": {"margin": 0.1}, "condition": "backlog - 3"}, "mutate"),
    ],
)
def test_invalid_edits_are_rejected(edit, operator):
    with pytest.raises(ValueError):
        compile_twins(SEED, edit, operator, donor=OTHER)


def test_conditional_child_respects_the_size_limit():
    tree = balanced(MAX_LEAVES)
    assert len(list(sites(tree))) == MAX_LEAVES
    with pytest.raises(ValueError, match="leaves"):
        compile_twins(tree, {"changes": {"width": 2}, "condition": "queue - 1"})
    # The unconditional child keeps the size of the parent and is still available.
    assert compile_twins(tree, {"changes": {"width": 2}}, conditional=False).u
