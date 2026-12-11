"""Shared machinery of the comparison methods that generate whole programs.

EoH, ReEvo, EvoDR and independent sampling ask a language model for complete
programs and evaluate each one on a fixed set of cases (the fitness set), as
their original versions do. All of them

  * write programs in the same language as PCE and under the same budgets;
  * start from the same public starting program, which is evaluated and
    belongs to the initial population;
  * handle an unusable answer in the same way as PCE: it is returned once
    with the error text, and the repair request counts as a call.

The fitness set consists of the first ``fitness_blocks`` balanced blocks of
the validation cases. The output of a run is the valid program with the
lowest mean tardiness on the fitness set.
"""

from dataclasses import dataclass

from rhca.dsl.program import SEED
from rhca.search.common import prompts
from rhca.search.evaluation import balanced_blocks
from rhca.search.space import read_program
from rhca.util import seed_for

SEED_DESCRIPTION = "Public starting program: forecast, visible and urgent layout candidates priced by projected tardiness, ATC dispatching."


@dataclass
class Individual:
    pid: str
    program: dict
    description: str
    fitness: float
    origin: str
    extra: dict | None = None

    def public(self):
        return {"program": self.pid, "fitness": self.fitness, "origin": self.origin,
                "description": self.description}


class WholeProgramSearch:
    def __init__(self, run, method):
        self.run = run
        self.ev = run.evaluator
        self.s = run.settings
        self.text = prompts(method)
        blocks = balanced_blocks(run.cases["validation"], seed_for(f"{run.seed}/validation"))
        self.fitness_cases = [spec for block in blocks[: self.s["fitness_blocks"]] for spec in block]
        self.best = None
        self.evaluated = 0
        self.rejected = 0

    # -- evaluation -----------------------------------------------------

    def evaluate(self, drafts):
        """Fitness of (program, description, origin) drafts; None for a program that fails.

        All drafts are simulated in one batch. ``OutOfBudget`` propagates.
        """
        keys = [self.ev.key(program) for program, _, _ in drafts]
        self.ev.run([(pid, self.fitness_cases, ()) for pid in keys])
        out = []
        for pid, (_, description, origin) in zip(keys, drafts, strict=True):
            fitness = self.ev.mean(pid, self.fitness_cases)
            self.evaluated += 1
            if fitness is None:
                out.append(None)
                continue
            individual = Individual(pid, self.ev.program(pid), description, fitness, origin)
            if self.best is None or fitness < self.best.fitness:
                self.best = individual
            out.append(individual)
        if self.best is not None:
            self.run.note(self.best.pid)
        return out

    def seed(self):
        individual = self.evaluate([(dict(SEED), SEED_DESCRIPTION, "seed")])[0]
        if individual is None:
            raise ValueError("the public starting program failed on a design-time case")
        return individual

    # -- generation -----------------------------------------------------

    @staticmethod
    def read(reply, problem):
        """(program, description) of a reply; raises ``ValueError`` with the reason."""
        if "program" not in reply:
            raise ValueError(problem or 'the reply has no "program" field')
        description = reply.get("description", "")
        if not isinstance(description, str):
            raise ValueError("description must be a string")
        return read_program(reply["program"]), description.strip()[:300]

    def generate(self, requests):
        """Ask for programs and evaluate them.

        ``requests`` is a list of (name, role, instruction, packet, origin).
        Returns one entry per request: an ``Individual``, or None when the
        request was not issued (budget), the answer stayed unusable after one
        repair, or the program failed in simulation.
        """
        cap = self.s["caps"]["program"]
        issued = self.run.ask_many(
            [(name, role, instruction, packet, cap) for name, role, instruction, packet, _ in requests],
            list_field="program",
        )
        drafts, repairs = {}, []
        for index, (reply, problem) in enumerate(issued):
            try:
                drafts[index] = self.read(reply, problem)
            except ValueError as exc:
                name, role, instruction, packet, _ = requests[index]
                repairs.append((index, (
                    name + "-repair", role, instruction + "\n" + self.text["repair"],
                    {**packet, "error": str(exc)[:300], "previous_reply": reply}, cap,
                )))
        if repairs:
            answers = self.run.ask_many([request for _, request in repairs], list_field="program")
            for (index, _), (reply, problem) in zip(repairs, answers):
                try:
                    drafts[index] = self.read(reply, problem)
                except ValueError:
                    self.rejected += 1
            self.rejected += len(repairs) - len(answers)
        order = sorted(drafts)
        individuals = self.evaluate([(*drafts[i], requests[i][4]) for i in order]) if order else []
        out = [None] * len(requests)
        for index, individual in zip(order, individuals, strict=True):
            out[index] = individual
        return out

    def describe(self, individual, **extra):
        """A heuristic as it is shown to the language model."""
        return {"description": individual.description, "program": individual.program,
                "mean_tardiness_minutes": round(individual.fitness, 3), **extra}

    def finish(self, **extra):
        return self.run.finish(
            self.best.pid,
            fitness=self.best.fitness,
            fitness_cases=len(self.fitness_cases),
            programs_evaluated=self.evaluated,
            answers_rejected=self.rejected,
            **extra,
        )
