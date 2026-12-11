"""Canonical form, size and simplification candidates of a program.

``canonical`` removes structure that cannot change behaviour:

  * a switch whose branches are equal is replaced by the branch;
  * a switch with a constant condition is replaced by the selected branch;
  * a switch that repeats the condition of an enclosing switch is replaced by
    the branch that the enclosing switch already selected (all switches of one
    event read the same feature values).

Two programs with the same canonical form take the same action in every
state. The converse does not hold: the canonical form is not a decision
procedure for equivalence.
"""

from rhca.dsl.expression import Expression
from rhca.dsl.features import OBS
from rhca.dsl.program import MAX_DEPTH, MAX_LEAVES, Program, conditions, sites, validate
from rhca.util import json_digest


def canonical(tree, *, max_leaves=MAX_LEAVES, max_depth=MAX_DEPTH):
    """The canonical form of a program; raises ``ValueError`` if it is invalid."""

    def walk(node, known):
        if not isinstance(node, dict):
            raise ValueError("a program is a leaf or a switch node")
        if "switch" not in node:
            return Program(node).data
        if set(node) != {"switch", "then", "else"}:
            raise ValueError("a switch node has exactly switch, then and else")
        test = Expression(node["switch"], OBS)
        if not test.variables:
            return walk(node["then" if test(*[0.0] * len(OBS)) > 0 else "else"], known)
        if test.source in known:
            return walk(node["then" if known[test.source] else "else"], known)
        yes = walk(node["then"], {**known, test.source: True})
        no = walk(node["else"], {**known, test.source: False})
        return yes if yes == no else {"switch": test.source, "then": yes, "else": no}

    return validate(walk(tree, {}), max_leaves=max_leaves, max_depth=max_depth)


def program_id(tree):
    """Content hash of the canonical form."""
    return json_digest(canonical(tree))


def complexity(tree):
    """Size of a program: leaves, switches, nesting depth and expression nodes."""
    leaves = [leaf for _, leaf in sites(tree)]
    tests = [source for _, source in conditions(tree)]
    distinct = {Program(leaf).id: leaf for leaf in leaves}
    nodes = sum(Expression(source, OBS).nodes for source in tests)
    for leaf in distinct.values():
        program = Program(leaf)
        nodes += program.gate.nodes + program.layout.nodes + program.dispatch.nodes

    def depth(node):
        return 1 + max(depth(node["then"]), depth(node["else"])) if "switch" in node else 0

    return {
        "leaves": len(leaves),
        "distinct_leaves": len(distinct),
        "switches": len(tests),
        "depth": depth(tree),
        "expression_nodes": nodes,
    }


def replace_at(tree, path, subtree):
    """A copy of ``tree`` with the node at ``path`` replaced."""
    if not path:
        return subtree
    return {**tree, path[0]: replace_at(tree[path[0]], path[1:], subtree)}


def node_at(tree, path):
    for key in path:
        tree = tree[key]
    return tree


def removals(tree):
    """Programs obtained by replacing one switch with one of its branches.

    Returns a list of (switch index in ``conditions`` order, kept branch,
    canonical program), without duplicates and without the program itself.
    """
    base = canonical(tree)
    seen = {json_digest(base)}
    out = []
    for index, (path, _) in enumerate(conditions(base)):
        for branch in ("then", "else"):
            candidate = canonical(replace_at(base, path, node_at(base, path)[branch]))
            key = json_digest(candidate)
            if key not in seen:
                seen.add(key)
                out.append((index, branch, candidate))
    return out
