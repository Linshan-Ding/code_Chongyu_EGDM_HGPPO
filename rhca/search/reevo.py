"""Reflective Evolution (ReEvo) in the scheduling-program language.

After Ye et al., "ReEvo: Large Language Models as Hyper-Heuristics with
Reflective Evolution", NeurIPS 2024 (Section 4 and Appendix B):

  initialisation  the seed program is evaluated and becomes the elite; the
                  generator writes the initial population from the seed;
  selection       pairs of valid parents are drawn at random; a pair with
                  equal objective values is drawn again (the elite joins the
                  candidates when it is not in the population);
  short-term reflection  the reflector compares the worse and the better
                  parent of a pair and gives a hint;
  crossover       the generator writes an offspring from the pair and the hint;
  long-term reflection   the reflector merges the prior long-term reflection
                  with the new hints;
  elitist mutation       the generator mutates the elite according to the
                  long-term reflection.

The offspring of the crossover replace the population, and the mutated
programs are added to it, as in the authors' implementation. Differences
from the original are listed in docs/protocol.md.
"""

from rhca.search.common import BudgetExhausted
from rhca.search.evaluation import OutOfBudget
from rhca.search.whole import WholeProgramSearch


def select_pairs(population, count, rng):
    """``count`` pairs of distinct parents with different objective values, or None."""
    if len(population) < 2:
        return None
    pairs = []
    for _ in range(1000):
        a, b = rng.sample(population, 2)
        if a.fitness != b.fitness:
            pairs.append((a, b) if a.fitness > b.fitness else (b, a))  # (worse, better)
            if len(pairs) == count:
                return pairs
    return None


def run(context):
    search = WholeProgramSearch(context, "reevo")
    s, text = context.settings, search.text
    size = s["population"]
    mutations = int(size * s["mutation_rate"])
    generator = lambda name: text["generator"] + "\n" + text[name]  # noqa: E731
    reflector = lambda name: text["reflector"] + "\n" + text[name]  # noqa: E731
    reflection_cap = s["caps"]["reflection"]
    iteration, stopped, long_term = 0, None, ""
    try:
        seed = search.seed()
        created = search.generate([
            (f"i000-init-{i:02d}", "reevo-generator", generator("init"),
             {"seed_program": seed.program, "long_term_reflection": long_term, "sample": i}, "init")
            for i in range(s["initial_population"])
        ])
        population = [x for x in created if x is not None]
        context.record("iteration-000", {"iteration": 0, "usage": context.usage(),
                                         "population": [x.public() for x in population]})
        while stopped is None:
            if not context.can_ask():
                stopped = "language-model budget exhausted"
                break
            iteration += 1
            rng = context.rng(f"reevo/{iteration}")
            pool = population if any(x.pid == search.best.pid for x in population) \
                else [search.best, *population]
            # Without two valid programs of different objective values the
            # original stops with an error; here the iteration keeps its
            # elitist mutation, which restores diversity.
            pairs = select_pairs(pool, size, rng) or []
            asked = context.calls
            answers = context.ask_many([
                (f"i{iteration:03d}-short-{k:02d}", "reevo-reflector", reflector("short_term"),
                 {"worse_program": worse.program, "better_program": better.program}, reflection_cap)
                for k, (worse, better) in enumerate(pairs)
            ], list_field="reflection")
            hints = [str(reply.get("reflection", ""))[:400] for reply, _ in answers]
            pairs = pairs[: len(hints)]
            offspring = search.generate([
                (f"i{iteration:03d}-cross-{k:02d}", "reevo-generator", generator("crossover"),
                 {"worse_program": worse.program, "better_program": better.program, "reflection": hint},
                 "crossover")
                for k, ((worse, better), hint) in enumerate(zip(pairs, hints))
            ])
            population = [x for x in offspring if x is not None]
            if hints and context.can_ask():
                reply, _ = context.ask(
                    f"i{iteration:03d}-long", "reevo-reflector", reflector("long_term"),
                    {"prior_reflection": long_term, "new_insights": hints}, reflection_cap,
                    list_field="reflection")
                long_term = str(reply.get("reflection", long_term))[:800]
            mutated = search.generate([
                (f"i{iteration:03d}-mutate-{k:02d}", "reevo-generator", generator("mutation"),
                 {"prior_reflection": long_term, "program": search.best.program, "sample": k}, "mutation")
                for k in range(mutations)
            ])
            population += [x for x in mutated if x is not None]
            context.record(f"iteration-{iteration:03d}", {
                "iteration": iteration,
                "short_term_reflections": hints,
                "long_term_reflection": long_term,
                "offspring": [None if x is None else x.public() for x in offspring],
                "mutated": [None if x is None else x.public() for x in mutated],
                "elite": search.best.public(),
                "usage": context.usage(),
            })
            if context.calls == asked:
                stopped = "no request could be issued"
    except OutOfBudget:
        stopped = "simulation budget exhausted"
    except BudgetExhausted:
        stopped = "language-model budget exhausted"
    finally:
        context.evaluator.close()
    return search.finish(iterations=iteration, stopped=stopped, long_term_reflection=long_term)
