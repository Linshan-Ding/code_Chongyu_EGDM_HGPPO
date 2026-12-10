"""Genetic programming hyper-heuristic (GPHH) on the scheduling-program language.

A strongly typed tree GP that searches the same language, under the same size
limits, as the methods that use a language model. An individual is a program:
a leaf, or a switch tree over leaves. Its evolvable parts are typed:

  dispatch, layout, gate   expression trees of a leaf, each over the variables
                           of its field;
  condition                expression tree of a switch, over the state features;
  parameters               discrete fields of a leaf (generators, width, pairs,
                           margin, look-ahead settings);
  structure                the switch tree itself.

Variation follows the usual GPHH for dynamic scheduling (Koza-style, as in
Nguyen, Mei and Zhang, "Genetic programming for production scheduling: a
survey with a unified framework", Complex & Intelligent Systems, 2017):
tournament selection, subtree crossover between parts of the same type,
subtree mutation, reproduction and elitism; the initial expression trees come
from ramped half-and-half. As is common for dynamic problems, every generation
is evaluated on a new batch of training cases (short development cases in
rotation). When the simulation budget is used up, the best individuals of
the last generation are evaluated on the fitness set of the whole-program
baselines, and the best of them (or the public starting program, which every
method starts from) is the output of the run.

The method uses no language model. Its budget is the simulation budget alone.
"""

import ast
import math

from rhca.dsl.canonical import canonical, complexity, node_at, replace_at
from rhca.dsl.edits import compile_leaf, decode_leaf
from rhca.dsl.expression import Expression
from rhca.dsl.features import OBS
from rhca.dsl.program import DISPATCH, FORECASTS, GATE, LAYOUT, SEED, conditions, sites
from rhca.dsl.projection import VALUES as PROJECTION_VALUES
from rhca.search.common import cost_of
from rhca.search.evaluation import OutOfBudget, balanced_blocks
from rhca.search.evidence import incumbent_evidence
from rhca.search.space import MARGINS, cuts_from
from rhca.util import seed_for

SCOPES = {"dispatch": DISPATCH, "layout": LAYOUT, "gate": GATE, "condition": OBS}
BINARY = ("+", "-", "*", "/")
CALLS = ("min", "max")
OPERATORS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
FAILED = math.inf


# -- expression trees ------------------------------------------------------
# A tree is a variable name (str), a constant (float) or a tuple
# (function, child, ...) with function in + - * / min max abs log1p neg.

def parse(source):
    """Tree of an expression of the language."""

    def walk(node):
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            inner = walk(node.operand)
            return inner if isinstance(node.op, ast.UAdd) else ("neg", inner)
        if isinstance(node, ast.BinOp):
            return (OPERATORS[type(node.op)], walk(node.left), walk(node.right))
        return (node.func.id, *[walk(arg) for arg in node.args])

    return walk(ast.parse(source, mode="eval").body)


def text(tree):
    """Source of a tree, fully parenthesised."""
    if isinstance(tree, str):
        return tree
    if isinstance(tree, float):
        return repr(tree) if tree >= 0 else f"({tree!r})"
    head, *children = tree
    if head == "neg":
        return f"(-{text(children[0])})"
    if head in BINARY:
        return f"({text(children[0])} {head} {text(children[1])})"
    return f"{head}({', '.join(text(child) for child in children)})"


def positions(tree, path=()):
    """Paths of all nodes of a tree, the root first."""
    yield path
    if isinstance(tree, tuple):
        for index, child in enumerate(tree[1:], 1):
            yield from positions(child, (*path, index))


def subtree(tree, path):
    for index in path:
        tree = tree[index]
    return tree


def graft(tree, path, new):
    if not path:
        return new
    index = path[0]
    return (*tree[:index], graft(tree[index], path[1:], new), *tree[index + 1:])


def pick(rng, tree):
    """A random node: an inner node with probability 0.9 where there is one."""
    paths = list(positions(tree))
    inner = [path for path in paths if isinstance(subtree(tree, path), tuple)]
    outer = [path for path in paths if not isinstance(subtree(tree, path), tuple)]
    return rng.choice(inner if inner and (not outer or rng.random() < 0.9) else outer)


def constant(rng, scale=None):
    if scale:
        return float(rng.choice(scale))
    return round(rng.uniform(-2.0, 2.0), 2)


def terminal(rng, kind):
    """A variable of the scope (probability 0.8) or an ephemeral random constant."""
    if rng.random() < 0.8:
        return rng.choice(SCOPES[kind])
    return constant(rng)


def grow(rng, kind, depth, *, full=False):
    """A random tree of at most ``depth`` levels of functions."""
    if depth == 0 or (not full and rng.random() < 0.3):
        return terminal(rng, kind)
    head = rng.choice(BINARY + CALLS)
    return (head, grow(rng, kind, depth - 1, full=full), grow(rng, kind, depth - 1, full=full))


def threshold(rng, cuts):
    """A condition tree ``feature - cut`` or ``cut - feature`` at a measured quantile."""
    name = rng.choice(OBS)
    cut = constant(rng, cuts[name])
    return ("-", name, cut) if rng.random() < 0.5 else ("-", cut, name)


def ramped(rng, kind, low, high, cuts):
    if kind == "condition" and rng.random() < 0.7:
        return threshold(rng, cuts)
    return grow(rng, kind, rng.randint(low, high), full=rng.random() < 0.5)


def checked(tree, kind):
    """Normal source of a tree; raises ``ValueError`` beyond the limits of the language."""
    return Expression(text(tree), SCOPES[kind]).source


# -- programs --------------------------------------------------------------

def parts(program):
    """Typed expression sites of a program: {kind: [(path, key), ...]}."""
    out = {kind: [] for kind in SCOPES}
    for path, _ in sites(program):
        for kind in ("dispatch", "layout", "gate"):
            out[kind].append((path, kind))
    for path, _ in conditions(program):
        out["condition"].append((path, "switch"))
    return out


def nodes(program, path=()):
    """Paths of all program nodes (leaves and switches)."""
    yield path
    if "switch" in program:
        for key in ("then", "else"):
            yield from nodes(program[key], (*path, key))


def with_expression(program, site, source):
    path, key = site
    return replace_at(program, path, {**node_at(program, path), key: source})


PARAMETERS = ("generators", "width", "margin", "arrivals", "starts", "buffer")


def random_parameters(rng, fields):
    """A copy of flat leaf fields with one discrete field changed."""
    fields = dict(fields)
    name = rng.choice(PARAMETERS)
    if name == "generators":
        fields[name] = rng.sample([*FORECASTS, "visible", "urgent"], rng.randint(1, 4))
    elif name == "width":
        fields[name] = rng.choice([w for w in range(0, 7) if w != fields["width"]])
        fields["pairs"] = bool(fields[name] >= 2 and rng.random() < 0.3)
    elif name == "margin":
        fields[name] = rng.choice([m for m in MARGINS if m != fields["margin"]])
    else:
        fields[name] = rng.choice([v for v in PROJECTION_VALUES[name] if v != fields[name]])
    return fields


class Operators:
    """Random programs and variation, with all limits of the language enforced."""

    def __init__(self, settings, cuts):
        self.s = settings
        self.cuts = cuts
        self.low, self.high = settings["initial_depth"]

    def attempt(self, make, fallback):
        """The first valid canonical program that ``make`` produces, or the fallback."""
        for _ in range(self.s.get("attempts", 20)):
            try:
                program = canonical(make())
            except ValueError:
                continue
            if program != fallback:
                return program
        return fallback

    def random_leaf(self, rng, base, fields=("dispatch", "layout", "gate")):
        """``base`` with the named expressions replaced by random trees."""
        flat = decode_leaf(base)
        for kind in fields:
            flat[kind] = checked(ramped(rng, kind, self.low, self.high, self.cuts), kind)
        if len(fields) == 3:
            for _ in range(2):
                flat = random_parameters(rng, flat)
        return compile_leaf(flat)

    def initial(self, rng, index):
        """Individual ``index`` of the initial population (0 is the starting program)."""
        seed = canonical(SEED)
        if index == 0:
            return seed
        if index % 2:
            kind = ("dispatch", "layout", "gate")[(index // 2) % 3]
            return self.attempt(lambda: self.random_leaf(rng, seed, (kind,)), seed)
        return self.attempt(lambda: self.random_leaf(rng, seed), seed)

    # -- crossover ----------------------------------------------------------

    def crossover(self, rng, a, b):
        """One child of ``a`` that receives material of the same type from ``b``."""
        sites_a, sites_b = parts(a), parts(b)
        weights = dict(self.s["crossover_types"])
        if not sites_a["condition"] or not sites_b["condition"]:
            weights.pop("condition", None)
        if "switch" not in a and "switch" not in b:
            weights.pop("structure", None)

        def make():
            kind = rng.choices(list(weights), weights=list(weights.values()))[0]
            if kind == "structure":
                target = rng.choice(list(nodes(a)))
                source = rng.choice(list(nodes(b)))
                return replace_at(a, target, node_at(b, source))
            if kind == "parameters":
                path = rng.choice([path for path, _ in sites(a)])
                donor = decode_leaf(rng.choice([leaf for _, leaf in sites(b)]))
                flat = decode_leaf(node_at(a, path))
                name = rng.choice(PARAMETERS)
                flat[name] = donor[name]
                if name == "width":
                    flat["pairs"] = donor["pairs"]
                elif flat["width"] < 2:
                    flat["pairs"] = False
                return replace_at(a, path, compile_leaf(flat))
            site_a, site_b = rng.choice(sites_a[kind]), rng.choice(sites_b[kind])
            tree_a = parse(node_at(a, site_a[0])[site_a[1]])
            tree_b = parse(node_at(b, site_b[0])[site_b[1]])
            child = graft(tree_a, pick(rng, tree_a), subtree(tree_b, pick(rng, tree_b)))
            return with_expression(a, site_a, checked(child, kind))

        return self.attempt(make, a)

    # -- mutation -----------------------------------------------------------

    def mutation(self, rng, a):
        weights = dict(self.s["mutation_types"])
        if "switch" not in a:
            weights.pop("collapse", None)

        def make():
            kind = rng.choices(list(weights), weights=list(weights.values()))[0]
            leaves = [path for path, _ in sites(a)]
            if kind == "expression":
                available = parts(a)
                field = rng.choice([name for name in available if available[name]])
                site = rng.choice(available[field])
                tree = parse(node_at(a, site[0])[site[1]])
                new = ramped(rng, field, 1, self.s["mutation_depth"], self.cuts)
                return with_expression(a, site, checked(graft(tree, pick(rng, tree), new), field))
            if kind == "parameters":
                path = rng.choice(leaves)
                return replace_at(a, path, compile_leaf(random_parameters(rng, decode_leaf(node_at(a, path)))))
            if kind == "split":
                path = rng.choice(leaves)
                leaf = node_at(a, path)
                field = rng.choice(("dispatch", "layout", "gate"))
                other = self.random_leaf(rng, leaf, (field,)) if rng.random() < 0.5 else \
                    compile_leaf(random_parameters(rng, decode_leaf(leaf)))
                test = checked(threshold(rng, self.cuts), "condition")
                return replace_at(a, path, {"switch": test, "then": other, "else": leaf})
            path = rng.choice([path for path, _ in conditions(a)])  # collapse
            return replace_at(a, path, node_at(a, path)[rng.choice(("then", "else"))])

        return self.attempt(make, a)


def tournament(rng, population, size):
    return min(rng.sample(population, min(size, len(population))), key=lambda x: x[0])[1]


def run(context):
    s, ev = context.settings, context.evaluator
    rotation = balanced_blocks(context.cases["development"], seed_for(f"{context.seed}/development"))
    development = [spec for block in rotation for spec in block]
    validation = balanced_blocks(context.cases["validation"], seed_for(f"{context.seed}/validation"))
    fitness_cases = [spec for block in validation[: s["fitness_blocks"]] for spec in block]
    reserve = s["finalists"] * cost_of(fitness_cases)
    size = s["population"]

    def batch(generation):
        start = (generation * s["batch"]) % len(development)
        return [development[(start + i) % len(development)] for i in range(min(s["batch"], len(development)))]

    def fitness(pid, cases):
        value = ev.mean(pid, cases)
        return FAILED if value is None else value

    def measure(pids, cases, generation):
        """Fitness values on a batch; ``OutOfBudget`` when the generation does not fit."""
        requests = [(pid, cases, ()) for pid in dict.fromkeys(pids)]
        if ev.spent + ev.cost(requests) > ev.limit - reserve:
            raise OutOfBudget(f"generation {generation}")
        ev.run(requests)
        return [(fitness(pid, cases), pid) for pid in pids]

    generation, stopped = 0, None
    population = []
    seed = ev.key(SEED)
    try:
        ev.run([(seed, fitness_cases, ())])
        if not ev.valid(seed, fitness_cases):
            raise ValueError("the public starting program failed on a design-time case")
        context.note(seed)
        # Thresholds of random conditions: feature quantiles on the starting program's episodes.
        cases = batch(0)
        ev.run([(seed, cases, ())])
        evidence = incumbent_evidence(ev.program(seed), cases, ev.values(seed, cases),
                                      [ev.log(seed, spec) for spec in cases])
        operators = Operators(s, cuts_from(evidence))
        rng = context.rng("gphh/initial")
        pids = [ev.key(operators.initial(rng, index)) for index in range(size)]
        try:
            population = sorted(measure(pids, cases, 0))
        except OutOfBudget:
            population = [(fitness(seed, cases), seed)]
            stopped = "simulation budget exhausted before the first generation"
        while stopped is None:
            ranked = sorted(set(population))
            context.record(f"generation-{generation:03d}", {
                "generation": generation,
                "cases": [spec["instance_id"] for spec in cases],
                "best": {"program": ranked[0][1], "fitness": None if ranked[0][0] == FAILED else ranked[0][0]},
                "mean_fitness": sum(f for f, _ in ranked if f < FAILED) / max(1, sum(f < FAILED for f, _ in ranked)),
                "failed": sum(f == FAILED for f, _ in population),
                "distinct": len(ranked),
                "mean_leaves": sum(complexity(ev.program(pid))["leaves"] for _, pid in population) / len(population),
                "usage": context.usage(),
            })
            if s.get("generations") and generation >= s["generations"]:
                stopped = "generation limit reached"
                break
            generation += 1
            rng = context.rng(f"gphh/{generation}")
            children = [pid for _, pid in ranked[: s["elites"]]]
            while len(children) < size:
                draw = rng.random()
                a = ev.program(tournament(rng, population, s["tournament"]))
                if draw < s["crossover"]:
                    b = ev.program(tournament(rng, population, s["tournament"]))
                    child = operators.crossover(rng, a, b)
                elif draw < s["crossover"] + s["mutation"]:
                    child = operators.mutation(rng, a)
                else:
                    child = a
                children.append(ev.key(child))
            cases = batch(generation)
            try:
                population = sorted(measure(children, cases, generation))
            except OutOfBudget:
                generation -= 1
                stopped = "simulation budget exhausted"
                break
        # Final selection on the fitness set, best of the last generation first.
        finalists, seen = [], set()
        for value, pid in sorted(set(population)):
            if value < FAILED and pid not in seen and len(finalists) < s["finalists"]:
                seen.add(pid)
                finalists.append(pid)
        scores = {seed: fitness(seed, fitness_cases)}
        for pid in finalists:
            try:
                ev.run([(pid, fitness_cases, ())])
            except OutOfBudget:
                break
            scores[pid] = fitness(pid, fitness_cases)
        best = min(scores, key=lambda pid: (scores[pid], pid != seed, pid))
    finally:
        ev.close()
    return context.finish(
        best,
        fitness=scores[best],
        fitness_cases=len(fitness_cases),
        generations=generation,
        stopped=stopped,
        finalists={pid: (None if value == FAILED else value) for pid, value in scores.items()},
        programs_evaluated=ev.programs_evaluated(),
    )
