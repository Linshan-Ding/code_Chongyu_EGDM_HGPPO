"""A design run: identity, budgets, sealed language-model calls and records.

A design run is a deterministic function of its identity (method, settings,
seed), of the answers of the language model and of the simulator. Expensive
steps are memoised on disk: language-model answers as sealed calls, episodes
as witnesses. A run that is started again therefore re-executes from its
first step, reads what exists and continues where it stopped; every record
it writes a second time must equal the first (``immutable``).

Budgets, equal for all methods that use a language model:

  calls             logical language-model requests
  output_tokens     completion tokens of the received answers, reasoning
                    included (failed attempts are listed, not charged; see
                    rhca/llm/calls.py)
  simulated_orders  orders of all simulated episodes (see evaluation.py)
"""

import random
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import yaml

from rhca.config import CONFIGS
from rhca.dsl.canonical import complexity
from rhca.llm.calls import parse_reply, sealed_call
from rhca.search.evaluation import orders_of
from rhca.util import immutable, json_digest, seed_for

MINIMUM_TOKENS = 2048  # a request with a smaller limit is not issued

SCENARIOS = {
    "D1": "steady arrivals and a fixed product mix",
    "D2": "an arrival burst in the middle of the horizon",
    "D3": "the dominant product type switches at mid-horizon",
    "D4": "the arrival rate and the dominant product type change twice",
    "D5": "a batch of urgent orders arrives in the middle of the horizon",
}


class BudgetExhausted(Exception):
    """No call or token budget is left for a required request."""


@lru_cache(maxsize=None)
def prompts(name):
    """Role instructions of a method (configs/prompts/<name>.yaml)."""
    return yaml.safe_load((CONFIGS / "prompts" / f"{name}.yaml").read_text(encoding="utf8"))


@lru_cache(maxsize=1)
def task_text():
    return (CONFIGS / "prompts" / "task.md").read_text(encoding="utf8").strip()


def cases_text(cases):
    """One paragraph that describes the design-time cases (the same for all methods)."""
    sizes, scenarios, loads, relocation, due = {}, set(), set(), set(), set()
    for spec in cases:
        p = spec["parameters"]
        shape = p["instance_parameters"]
        entry = sizes.setdefault(p["scale"], dict(shape, low=shape["J"], high=shape["J"]))
        entry["low"], entry["high"] = min(entry["low"], shape["J"]), max(entry["high"], shape["J"])
        scenarios.add(p["scenario"])
        loads.add(p["load_ratio"])
        relocation.add(p["relocation_multiplier"])
        due.add(tuple(p.get("due_factor") or ()))
    lines = ["# Cases", "", "The program is evaluated on cases of these sizes:"]
    for name, e in sorted(sizes.items(), key=lambda item: item[1]["S"]):
        count = str(e["high"]) if e["low"] == e["high"] else f"{e['low']} to {e['high']}"
        lines.append(f"- {name}: {e['S']} stages, {e['M']} cells, {e['H']} workers, {e['R']} robots, "
                     f"{e['V']} product types, {count} orders.")
    lines.append("Demand scenarios: " + "; ".join(
        f"{name} ({SCENARIOS.get(name, 'see the benchmark description')})" for name in sorted(scenarios)) + ".")
    lines.append("Nominal utilisation of the bottleneck stage: "
                 + ", ".join(f"{x:g}" for x in sorted(loads)) + ". Relocation times are multiplied by "
                 + " or ".join(f"{x:g}" for x in sorted(relocation)) + ".")
    spans = sorted(d for d in due if d)
    if spans:
        lines.append("The due date of an order is its release time plus a factor, drawn uniformly from "
                     + " or ".join(f"[{a:g}, {b:g}]" for a, b in spans)
                     + ", times the minimum processing time of its route.")
    return "\n".join(lines)


class Run:
    """Context of one design run."""

    def __init__(self, directory, method, settings, seed, budget, client, evaluator, cases,
                 *, concurrency=4):
        self.directory = Path(directory)
        self.concurrency = max(1, int(concurrency))  # machine setting; results do not depend on it
        self.method = method
        self.settings = settings
        self.seed = int(seed)
        self.budget = dict(budget)
        self.client = client
        self.evaluator = evaluator
        self.cases = cases
        self.calls = 0
        self.tokens = 0
        self.charges = []
        self.trajectory = []
        everything = [spec for panel in cases.values() for spec in panel]
        self.system_prefix = task_text() + "\n\n" + cases_text(everything)
        self.identity = immutable(self.directory / "run.json", {
            "method": method,
            "seed": self.seed,
            "settings": settings,
            "budget": self.budget,
            "client": client.identity() if client is not None else None,
            "cases": {name: json_digest(panel) for name, panel in cases.items()},
            "system_prefix_sha256": json_digest(self.system_prefix),
        })

    def rng(self, label):
        return random.Random(seed_for(f"{self.seed}/{label}"))

    # -- language model ---------------------------------------------------

    def can_ask(self, count=1):
        return (
            self.client is not None
            and self.calls + count <= self.budget["calls"]
            and self.tokens + count * MINIMUM_TOKENS <= self.budget["output_tokens"]
        )

    def _limit(self, cap, reserved=0):
        return min(int(cap), self.budget["output_tokens"] - self.tokens - reserved)

    def _call(self, name, role, instruction, packet, limit, list_field):
        answer, finish, charge = sealed_call(
            self.directory / "calls" / name, self.client, role,
            self.system_prefix + "\n\n" + instruction.strip(), packet, limit,
            context={"method": self.method, "seed": self.seed, "call": name},
        )
        reply, problem = parse_reply(answer, finish, list_field)
        return reply, problem, {"call": name, **charge}

    def _book(self, charge):
        self.calls += 1
        self.tokens += charge["output_tokens_charged"]
        self.charges.append(charge)

    def ask(self, name, role, instruction, packet, cap, *, list_field="edits"):
        """One sealed request. Returns (reply object, problem text or None)."""
        if not self.can_ask():
            raise BudgetExhausted(name)
        reply, problem, charge = self._call(name, role, instruction, packet, self._limit(cap), list_field)
        self._book(charge)
        return reply, problem

    def ask_many(self, requests, *, list_field="edits"):
        """Independent requests (name, role, instruction, packet, cap), issued concurrently.

        The token limit of every request is fixed before any of them is sent
        (each earlier request of the batch is assumed to use its whole limit),
        so the result does not depend on the order in which answers arrive.
        Requests beyond the call or token budget are dropped from the end;
        returns one (reply, problem) per issued request.
        """
        issued, reserved = [], 0
        for name, role, instruction, packet, cap in requests:
            limit = self._limit(cap, reserved)
            if self.client is None or self.calls + len(issued) >= self.budget["calls"] or limit < MINIMUM_TOKENS:
                break
            issued.append((name, role, instruction, packet, limit, list_field))
            reserved += limit
        if not issued:
            return []
        with ThreadPoolExecutor(min(self.concurrency, len(issued))) as pool:
            results = list(pool.map(lambda args: self._call(*args), issued))
        for _, _, charge in results:
            self._book(charge)
        return [(reply, problem) for reply, problem, _ in results]

    # -- records ----------------------------------------------------------

    def record(self, name, value):
        return immutable(self.directory / "records" / f"{name}.json", value)

    def usage(self):
        return {"calls": self.calls, "output_tokens": self.tokens,
                "simulated_orders": self.evaluator.spent}

    def note(self, pid):
        """Remember that ``pid`` became the output of the run at the current spending."""
        if not self.trajectory or self.trajectory[-1]["program"] != pid:
            self.trajectory.append({**self.usage(), "program": pid})

    def _validation(self, pid):
        """Mean tardiness on the validation cases, if the run has all of these episodes."""
        cases = self.cases.get("validation", [])
        if not cases or any(self.evaluator.known(pid, spec) is None for spec in cases):
            return None
        return self.evaluator.mean(pid, cases)

    def finish(self, pid, **extra):
        """Write the final record of the run and return it.

        The trajectory lists every program that was the output of the run at
        some point, with the spending at which it became the output and its
        mean tardiness on the validation cases where the run knows it.
        """
        program = self.evaluator.program(pid)
        self.note(pid)
        trajectory = [{**step, "validation_mean_tardiness": self._validation(step["program"])}
                      for step in self.trajectory]
        tokens = {
            key: sum(c[key] for c in self.charges)
            for key in ("completion_tokens", "reasoning_tokens", "content_tokens", "prompt_tokens",
                        "cached_prompt_tokens", "unknown_output_tokens", "output_tokens_charged")
        }
        if self.client and self.client.identity().get("backend") == "codex-exec":
            tokens["unknown_output_tokens_is_upper_bound"] = all(
                c.get("unknown_output_tokens_is_upper_bound", True) for c in self.charges)
        return immutable(self.directory / "result.json", {
            "status": "complete",
            "method": self.method,
            "seed": self.seed,
            "program": program,
            "program_id": pid,
            "complexity": complexity(program),
            "calls": self.calls,
            "tokens": tokens,
            "truncated_calls": sum(c["finish_reason"] != "stop" for c in self.charges),
            "charges": self.charges,
            "ledger": self.evaluator.ledger(),
            "budget": self.budget,
            "trajectory": trajectory,
            "programs": {step["program"]: self.evaluator.program(step["program"])
                         for step in self.trajectory},
            **extra,
        })


def cost_of(cases):
    return sum(orders_of(spec) for spec in cases)
