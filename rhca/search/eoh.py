"""Evolution of Heuristics (EoH) in the scheduling-program language.

After Liu et al., "Evolution of Heuristics: Towards Efficient Automatic
Algorithm Design Using Large Language Model", ICML 2024 (Section 3):

  * a heuristic is a description in natural language and a program;
  * the population of N heuristics is initialised by N requests;
  * in every generation each of the five prompt strategies E1, E2, M1, M2 and
    M3 is used N times on parents drawn from the current population with
    probability proportional to 1 / (rank + N); E1 and E2 read p parents;
  * new feasible heuristics join the population and the N best survive.

Differences from the original are listed in docs/protocol.md (budget-scaled
population, starting program in the initial population, programs instead of
Python code, one repair request for an unusable answer).
"""

from rhca.search.common import BudgetExhausted
from rhca.search.evaluation import OutOfBudget
from rhca.search.whole import WholeProgramSearch

STRATEGIES = ("e1", "e2", "m1", "m2", "m3")


def manage(population, size):
    """The ``size`` best heuristics with distinct fitness values."""
    unique, seen = [], set()
    for individual in sorted(population, key=lambda x: x.fitness):
        if individual.fitness not in seen:
            seen.add(individual.fitness)
            unique.append(individual)
    return unique[:size]


def select(population, count, rng):
    """Parents drawn with probability proportional to 1 / (rank + N)."""
    ranked = sorted(population, key=lambda x: x.fitness)
    weights = [1.0 / (rank + 1 + len(ranked)) for rank in range(len(ranked))]
    return rng.choices(ranked, weights=weights, k=count)


def run(context):
    search = WholeProgramSearch(context, "eoh")
    s, text = context.settings, search.text
    size, parents = s["population"], s["parents"]
    generation, stopped = 0, None
    population = []
    try:
        population = [search.seed()]
        created = search.generate([
            (f"g000-i1-{i:02d}", "eoh-i1", text["i1"] + "\n" + text["format"], {"sample": i}, "i1")
            for i in range(size)
        ])
        population = manage([x for x in population + created if x is not None], size)
        context.record("generation-000", {"generation": 0, "usage": context.usage(),
                                          "population": [x.public() for x in population]})
        while stopped is None:
            if not context.can_ask():
                stopped = "language-model budget exhausted"
                break
            generation += 1
            rng = context.rng(f"eoh/{generation}")
            requests = []
            for strategy in STRATEGIES:
                for i in range(size):
                    count = min(parents, len(population)) if strategy in ("e1", "e2") else 1
                    chosen = select(population, count, rng)
                    packet = {"programs": [search.describe(x) for x in chosen]} if count > 1 or \
                        strategy in ("e1", "e2") else search.describe(chosen[0])
                    requests.append((f"g{generation:03d}-{strategy}-{i:02d}", f"eoh-{strategy}",
                                     text[strategy] + "\n" + text["format"], packet, strategy))
            created = search.generate(requests)
            population = manage(population + [x for x in created if x is not None], size)
            context.record(f"generation-{generation:03d}", {
                "generation": generation,
                "created": [None if x is None else x.public() for x in created],
                "population": [x.public() for x in population],
                "usage": context.usage(),
            })
    except OutOfBudget:
        stopped = "simulation budget exhausted"
    except BudgetExhausted:
        stopped = "language-model budget exhausted"
    finally:
        context.evaluator.close()
    return search.finish(generations=generation, stopped=stopped)
