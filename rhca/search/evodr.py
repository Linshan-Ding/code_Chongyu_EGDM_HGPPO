"""EvoDR in the scheduling-program language.

After Qiu et al., "EvoDR: Evolving Dispatching Rules via Large Language Model
for Dynamic Flexible Assembly Flow Shop Scheduling", IEEE Transactions on
Evolutionary Computation, 2026 (Section III and Algorithm 1):

  * two experts: LLM-A generates rules, LLM-S analyses rules (strengths,
    weaknesses, suggestions) relative to the best and the worst rule found;
  * elite-knowledge-guided initialisation: the elite rule is evaluated, LLM-S
    analyses it, and LLM-A writes the initial population from the rule, its
    score and the analysis;
  * hybrid evaluation: the simulated fitness alone decides the best rule,
    parent selection and survival; the analysis of LLM-S enters only the
    generation prompt;
  * in every iteration the operators C1 (dominance-fusion crossover), C2
    (exploratory crossover), M1 (directed optimisation) and M2 (parameter
    tuning) are applied one after the other to parents chosen by tournament;
    C1 and M1 read an analysis of their parents by LLM-S;
  * elite survival: the best P rules of the population and the offspring.

Differences from the original are listed in docs/protocol.md.
"""

from rhca.search.common import BudgetExhausted
from rhca.search.evaluation import OutOfBudget
from rhca.search.whole import WholeProgramSearch

OPERATORS = (("c1", 2, True), ("c2", 2, False), ("m1", 1, True), ("m2", 1, False))


def tournament(population, count, size, rng):
    """``count`` distinct parents, each the best of ``size`` random rules."""
    chosen, pool = [], list(population)
    for _ in range(min(count, len(pool))):
        winner = min(rng.sample(pool, min(size, len(pool))), key=lambda x: x.fitness)
        chosen.append(winner)
        pool.remove(winner)
    return chosen


def survive(population, size):
    unique = {x.pid: x for x in sorted(population, key=lambda x: x.fitness, reverse=True)}
    return sorted(unique.values(), key=lambda x: x.fitness)[:size]


def run(context):
    search = WholeProgramSearch(context, "evodr")
    s, text = context.settings, search.text
    size = s["population"]
    expert_cap = s["caps"]["analysis"]
    iteration, stopped = 0, None

    def analysis_request(name, rules, population):
        ranked = sorted(population, key=lambda x: x.fitness)
        return (name, "evodr-llm-s", text["scheduling_expert"], {
            "rules": [search.describe(x) for x in rules],
            "best_rule": search.describe(ranked[0]),
            "worst_rule": search.describe(ranked[-1]),
        }, expert_cap)

    def analysis(reply):
        return {k: str(reply.get(k, ""))[:400] for k in ("strengths", "weaknesses", "suggestions")}

    try:
        elite = search.seed()
        reply, _ = context.ask(*analysis_request("i000-analysis", [elite], [elite]),
                               list_field="suggestions")
        guidance = analysis(reply)
        created = search.generate([
            (f"i000-init-{i:02d}", "evodr-llm-a", text["init"] + "\n" + text["format"],
             {"elite_rule": search.describe(elite), "evaluation": guidance, "sample": i}, "init")
            for i in range(size)
        ])
        population = survive([elite, *[x for x in created if x is not None]], size)
        context.record("iteration-000", {"iteration": 0, "elite_evaluation": guidance,
                                         "population": [x.public() for x in population],
                                         "usage": context.usage()})
        while stopped is None:
            if not context.can_ask():
                stopped = "language-model budget exhausted"
                break
            iteration += 1
            rng = context.rng(f"evodr/{iteration}")
            plans = [(name, tournament(population, count, s["tournament"], rng), reads)
                     for name, count, reads in OPERATORS]
            reading = [(name, parents) for name, parents, reads in plans if reads]
            answers = context.ask_many([
                analysis_request(f"i{iteration:03d}-{name}-analysis", parents, population)
                for name, parents in reading
            ], list_field="suggestions")
            evaluations = {name: analysis(reply) for (name, _), (reply, _) in zip(reading, answers)}
            requests = []
            for name, parents, reads in plans:
                if reads and name not in evaluations:
                    continue  # no budget was left for the analysis
                packet = {"rules": [search.describe(x) for x in parents]}
                if reads:
                    packet["evaluation"] = evaluations[name]
                requests.append((f"i{iteration:03d}-{name}", "evodr-llm-a",
                                 text[name] + "\n" + text["format"], packet, name))
            offspring = search.generate(requests)
            population = survive(population + [x for x in offspring if x is not None], size)
            context.record(f"iteration-{iteration:03d}", {
                "iteration": iteration,
                "parents": {name: [x.pid for x in parents] for name, parents, _ in plans},
                "evaluations": evaluations,
                "offspring": {request[4]: None if x is None else x.public()
                              for request, x in zip(requests, offspring)},
                "population": [x.public() for x in population],
                "usage": context.usage(),
            })
    except OutOfBudget:
        stopped = "simulation budget exhausted"
    except BudgetExhausted:
        stopped = "language-model budget exhausted"
    finally:
        context.evaluator.close()
    return search.finish(iterations=iteration, stopped=stopped)
