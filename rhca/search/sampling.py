"""Independent sampling: the language model writes programs without evolution.

Every request is the initialisation request of EoH (prompt I1): design a new
program for the task. No request sees an earlier answer or a fitness value.
Programs are evaluated on the fitness set and the best one is the output of
the run, so the method differs from the evolutionary methods only in that it
has no feedback loop.
"""

from rhca.search.common import BudgetExhausted
from rhca.search.evaluation import OutOfBudget
from rhca.search.whole import WholeProgramSearch


def run(context):
    search = WholeProgramSearch(context, "eoh")
    s, text = context.settings, search.text
    size = s["batch"]
    batch, stopped = 0, None
    try:
        search.seed()
        while stopped is None:
            if not context.can_ask():
                stopped = "language-model budget exhausted"
                break
            batch += 1
            created = search.generate([
                (f"b{batch:03d}-{i:02d}", "sampling", text["i1"] + "\n" + text["format"],
                 {"sample": (batch - 1) * size + i}, "sample")
                for i in range(size)
            ])
            context.record(f"batch-{batch:03d}", {
                "batch": batch,
                "created": [None if x is None else x.public() for x in created],
                "best": search.best.public(),
                "usage": context.usage(),
            })
    except OutOfBudget:
        stopped = "simulation budget exhausted"
    except BudgetExhausted:
        stopped = "language-model budget exhausted"
    finally:
        context.evaluator.close()
    return search.finish(batches=batch, stopped=stopped)
