"""Exact equivalence of two programs on one episode, from a recorded event log.

A program maps the feature values of an event to the leaf that acts, and a
leaf decides from the simulator state only. Hence, if program B selects the
same leaf as program A at every event of A's episode on a case, the two
episodes are identical step by step and B's result equals A's without a
simulation. The test is sufficient, not necessary: two different leaves may
still take equal actions.

The log of an episode has one entry per event,
[time, accrued tardiness, *feature values] (see rhca/episode.py).
"""

from rhca.dsl.expression import Expression
from rhca.dsl.features import OBS
from rhca.dsl.program import Program

FIRST_FEATURE = 2  # index of the first feature value in a log entry


def selector(tree):
    """Function from a feature tuple to (leaf index in ``sites`` order, leaf id)."""
    leaves = []

    def compile_node(node):
        if "switch" in node:
            test = Expression(node["switch"], OBS)
            yes, no = compile_node(node["then"]), compile_node(node["else"])
            return lambda values: yes(values) if test(*values) > 0 else no(values)
        result = (len(leaves), Program(node).id)
        leaves.append(result)
        return lambda values: result

    return compile_node(tree)


def agree(a, b, log):
    """True if ``b`` selects the same leaf as ``a`` at every event of ``a``'s episode.

    Returns False when a condition of either program cannot be evaluated on
    a logged state.
    """
    pick_a, pick_b = selector(a), selector(b)
    try:
        return all(
            pick_a(values)[1] == pick_b(values)[1]
            for values in (entry[FIRST_FEATURE:] for entry in log)
        )
    except ValueError:
        return False


def leaf_events(tree, log):
    """Leaf index (``sites`` order) acting at every logged event."""
    pick = selector(tree)
    return [pick(entry[FIRST_FEATURE:])[0] for entry in log]


def coverage(tree, target, condition, log):
    """Events of the log at which leaf ``target`` acts, and those with a positive condition.

    ``target`` None counts every event. A condition that switches on a case
    has 0 < positive < reached.
    """
    pick = selector(tree)
    test = Expression(condition, OBS)
    reached = positive = 0
    for entry in log:
        values = entry[FIRST_FEATURE:]
        if target is None or pick(values)[0] == target:
            reached += 1
            positive += test(*values) > 0
    return reached, positive


def accrual_by_leaf(tree, log):
    """Tardiness accrued while each leaf was acting (adds up to the episode total)."""
    pick = selector(tree)
    totals = {}
    for entry in log:
        leaf = pick(entry[FIRST_FEATURE:])[0]
        totals[leaf] = totals.get(leaf, 0.0) + entry[1]
    return totals
