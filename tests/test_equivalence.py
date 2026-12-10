"""Exact equivalence of twin programs on an episode, decided from the event log."""

import math
import random

import pytest

from rhca.dsl.canonical import removals
from rhca.dsl.edits import compile_twins, root_form
from rhca.dsl.equivalence import accrual_by_leaf, agree, coverage, leaf_events
from rhca.dsl.program import SEED
from rhca.episode import simulate
from tests.conftest import v1_spec

SPEC = v1_spec(0)  # a small overloaded case: queues and late orders occur
PARENT = {"switch": "late - 0.2", "then": {**SEED, "dispatch": "wspt"}, "else": SEED}
CHANGE = {"dispatch": "0 - atc", "width": 3}


def run(tree, spec=SPEC):
    row, _, _, log = simulate(spec, {"program": tree})
    return row, log


def twins_for(condition, target=1, operator="local"):
    return compile_twins(PARENT, {"target": target, "changes": CHANGE, "condition": condition}, operator)


def test_log_attributes_all_tardiness_to_events():
    row, log = run(PARENT)
    assert len(log) == row["events"]
    assert math.isclose(sum(e[1] for e in log), row["z"] * row["orders"], rel_tol=1e-9, abs_tol=1e-6)
    by_leaf = accrual_by_leaf(PARENT, log)
    assert math.isclose(sum(by_leaf.values()), row["z"] * row["orders"], rel_tol=1e-9, abs_tol=1e-6)
    leaves = leaf_events(PARENT, log)
    assert [leaves.count(i) for i in range(2)] == row["usage"]
    assert row["reached"] == [row["events"]] and row["taken"] == [row["usage"][0]]
    assert 0 < row["usage"][0] < row["events"]  # both leaves act on this case


def test_condition_that_never_holds_gives_the_parent():
    twins = twins_for("backlog - 100")
    parent_row, parent_log = run(PARENT)
    assert coverage(twins.parent, twins.target, twins.condition, parent_log)[1] == 0
    assert agree(twins.parent, twins.h, parent_log)
    assert run(twins.h)[0]["trace"] == parent_row["trace"]
    assert run(twins.u)[0]["trace"] != parent_row["trace"]


def test_condition_that_always_holds_gives_the_unconditional_child():
    twins = twins_for("backlog + 1")
    u_row, u_log = run(twins.u)
    reached, positive = coverage(twins.unconditional, twins.target, twins.condition, u_log)
    assert reached == positive > 0
    assert agree(twins.unconditional, twins.h, u_log)
    assert run(twins.h)[0]["trace"] == u_row["trace"]
    assert not agree(twins.parent, twins.h, run(PARENT)[1])


@pytest.mark.parametrize("operator", ["local", "rewrite"])
def test_local_form_equals_root_form(operator):
    twins = twins_for("queue - 1.2", operator=operator)
    h_row, h_log = run(twins.h)
    assert run(root_form(twins))[0]["trace"] == h_row["trace"]
    # The condition really switches on this case, so the test is not vacuous.
    parent_row, parent_log = run(PARENT)
    reached, positive = coverage(twins.parent, twins.target, twins.condition, parent_log)
    assert 0 < positive < reached
    assert h_row["trace"] not in (parent_row["trace"], run(twins.u)[0]["trace"])


def test_edit_of_an_unused_leaf_changes_nothing():
    parent = {"switch": "backlog - 100", "then": {**SEED, "dispatch": "wspt"}, "else": SEED}
    twins = compile_twins(parent, {"target": 0, "changes": CHANGE, "condition": "queue - 1.2"})
    parent_row, parent_log = run(parent)
    assert agree(twins.parent, twins.u, parent_log) and agree(twins.parent, twins.h, parent_log)
    assert run(twins.u)[0]["trace"] == run(twins.h)[0]["trace"] == parent_row["trace"]


def test_agreement_is_sound_for_random_conditions():
    rng = random.Random(7)
    features = ("backlog", "queue", "late", "urgent", "concentration", "transit")
    scale = {"backlog": 21, "queue": 2.4, "late": 1.0, "urgent": 1.0, "concentration": 1.0, "transit": 0.11}
    parent_row, parent_log = run(PARENT)
    outcomes = set()
    for _ in range(12):
        name = rng.choice(features)
        cut = round(rng.uniform(0, scale[name]), 3)
        relation = rng.choice(["gt", "lt"])
        twins = twins_for([[name, relation, cut]], target=rng.randrange(2))
        u_row, u_log = run(twins.u)
        h_trace = run(twins.h)[0]["trace"]
        same_parent = agree(twins.parent, twins.h, parent_log)
        same_u = agree(twins.unconditional, twins.h, u_log)
        if same_parent:
            assert h_trace == parent_row["trace"]
        if same_u:
            assert h_trace == u_row["trace"]
        outcomes.add((same_parent, same_u))
    assert len(outcomes) >= 2  # the sample contains decided and undecided cases


def test_removal_of_a_switch_that_never_fires_is_exact():
    tree = {"switch": "backlog - 100", "then": {**SEED, "dispatch": "wspt"}, "else": PARENT}
    row, log = run(tree)
    kept = [(branch, program) for index, branch, program in removals(tree) if index == 0]
    exact = [program for branch, program in kept if agree(tree, program, log)]
    assert [branch for branch, _ in kept] == ["then", "else"] and len(exact) == 1
    assert run(exact[0])[0]["trace"] == row["trace"]
