"""Paired conditional evolution (PCE) and its ablations.

One round:

  1. evidence   regime-resolved evidence about the incumbent (K3);
  2. design     a diagnosis agent states a hypothesis, a design agent returns
                typed edits of the incumbent, one per slot;
  3. twins      every edit is compiled into an unconditional child U and a
                conditional child H (K1);
  4. compare    children are compared with the incumbent on identical cases
                in stages: screening and refinement on short cases, then the
                validation cases block by block (K2). A conditional child is
                simulated only where its condition switches; elsewhere it
                equals the incumbent exactly;
  5. promote    the best child replaces the incumbent if its paired
                difference on all validation cases is negative and a
                one-sided sign-flip test rejects "no improvement". A tie
                keeps the incumbent.

Every few rounds the incumbent is simplified: a switch is replaced by one of
its branches if the result is not worse on the validation cases.

Switches of the ablations (``settings``):

  conditional    False: only U is built (without K1)
  unconditional  False: only H is evaluated
  sequential     False: fixed numbers of cases and comparison of means
  coverage       False: H is screened on the common batch (random cases)
  resolved       False: score-only evidence (without K3)
  agents         "single": no diagnosis call
  designer       "random": random typed edits instead of a language model
"""

from dataclasses import dataclass, field

import numpy as np

from rhca.dsl.canonical import complexity, removals
from rhca.dsl.edits import compile_twins
from rhca.dsl.equivalence import coverage
from rhca.dsl.program import SEED
from rhca.search.common import BudgetExhausted, prompts
from rhca.search.evaluation import OutOfBudget, balanced_blocks, sign_flip_p
from rhca.search.evidence import edit_history, incumbent_evidence
from rhca.search.space import cuts_from, leaves_of, random_edit
from rhca.util import seed_for

OPERATORS = ("local", "local", "crossover", "rewrite", "local", "crossover")


@dataclass
class Child:
    slot: int
    kind: str                 # "unconditional", "conditional" or "simplified"
    pid: str
    relatives: tuple
    stratum: list | None = None   # cases in which a conditional child can differ
    share: float = 1.0            # size of the stratum relative to the pool
    cases: list = field(default_factory=list)
    estimate: float | None = None
    stage: str = "compiled"
    summary: dict = field(default_factory=dict)


def _round(value, digits=4):
    return None if value is None else round(float(value), digits)


class PCE:
    def __init__(self, run):
        self.run = run
        self.ev = run.evaluator
        self.s = run.settings
        self.development = run.cases["development"]
        self.validation = run.cases["validation"]
        self.d_blocks = balanced_blocks(self.development, seed_for(f"{run.seed}/development"))
        self.v_blocks = balanced_blocks(self.validation, seed_for(f"{run.seed}/validation"))
        self.d_order = [spec for block in self.d_blocks for spec in block]
        self.cursor = 0
        self.history = []
        self.population = {}
        self._evidence = {}

    # -- case batches ---------------------------------------------------

    def batch(self, start, count):
        """``count`` development cases in rotation order, from position ``start``."""
        n = len(self.d_order)
        return [self.d_order[(start + i) % n] for i in range(min(count, n))]

    def rotation(self, start):
        n = len(self.d_order)
        return [self.d_order[(start + i) % n] for i in range(n)]

    # -- incumbent ------------------------------------------------------

    def adopt(self, pid, relatives=()):
        """Make ``pid`` the incumbent. Returns False if it fails on a design-time case.

        The validation results are completed first. If the simulation budget
        ends before the development cases are complete, the program still
        becomes the incumbent (it is the output of the run) and ``OutOfBudget``
        is raised.
        """
        relatives = tuple(relatives)
        self.ev.run([(pid, self.validation, relatives)])
        if not self.ev.valid(pid, self.validation):
            return False
        try:
            self.ev.run([(pid, self.development, relatives)])
            complete = True
        except OutOfBudget:
            complete = False
        if complete and not self.ev.valid(pid, self.development):
            return False
        self.incumbent = pid
        self.population[pid] = self.ev.mean(pid, self.validation)
        self.run.note(pid)
        if not complete:
            raise OutOfBudget("development cases of the new incumbent")
        return True

    def evidence(self):
        pid = self.incumbent
        if pid not in self._evidence:
            logs = [self.ev.log(pid, spec) for spec in self.validation]
            self._evidence = {pid: incumbent_evidence(
                self.ev.program(pid), self.validation, self.ev.values(pid, self.validation), logs,
                resolved=self.s["resolved"])}
        return self._evidence[pid]

    def donors(self):
        ranked = sorted((mean, pid) for pid, mean in self.population.items() if pid != self.incumbent)
        return [pid for _, pid in ranked[: self.s["population"] - 1]]

    # -- design ---------------------------------------------------------

    def slots(self, donors):
        out = []
        for slot in range(self.s["edits"]):
            operator = OPERATORS[slot % len(OPERATORS)]
            if operator == "crossover" and not donors:
                operator = "local"
            out.append({"slot": slot, "operator": operator})
        return out

    def compile(self, edit, slot, tree, donors):
        """Twins of one returned edit; raises ``ValueError`` with a message for the designer."""
        if not isinstance(edit, dict):
            raise ValueError("an edit is a JSON object")
        body = {k: v for k, v in edit.items() if k not in ("slot", "donor")}
        if not self.s["conditional"]:
            body.pop("condition", None)
        donor = None
        if slot["operator"] == "crossover":
            index = edit.get("donor", 0)
            if type(index) is not int or not 0 <= index < len(donors):
                raise ValueError(f"donor must be an index from 0 to {len(donors) - 1}")
            donor = self.ev.program(donors[index])
        idea = body.get("idea", "")
        if not isinstance(idea, str):
            raise ValueError("idea must be a string")
        return compile_twins(tree, body, slot["operator"], donor=donor,
                             conditional=self.s["conditional"])

    def collect(self, reply, slots, tree, donors, edits, errors):
        items = reply.get("edits") if isinstance(reply, dict) else None
        wanted = {slot["slot"]: slot for slot in slots}
        for item in items if isinstance(items, list) else []:
            number = item.get("slot") if isinstance(item, dict) else None
            if type(number) is not int or number not in wanted or number in edits:
                continue
            try:
                edits[number] = (item, self.compile(item, wanted[number], tree, donors))
                errors.pop(number, None)
            except ValueError as exc:
                errors[number] = str(exc)[:300]
        for number in wanted:
            if number not in edits:
                errors.setdefault(number, "no edit was returned for this slot")

    def design(self, t, slots, donors):
        """Edits of the round: {slot: (edit as returned, twins)} and notes for the record."""
        tree = self.ev.program(self.incumbent)
        evidence = self.evidence()
        edits, errors, notes = {}, {}, {}
        if self.s["designer"] == "random":
            rng = self.run.rng(f"design/{t}")
            cuts = cuts_from(evidence)
            donor_trees = [self.ev.program(pid) for pid in donors]
            for slot in slots:
                for _ in range(40):
                    edit = random_edit(rng, slot, tree, donor_trees, cuts,
                                       conditional=self.s["conditional"])
                    try:
                        edits[slot["slot"]] = (edit, self.compile(edit, slot, tree, donors))
                        break
                    except ValueError:
                        continue
            return edits, notes
        text = prompts("pce")
        packet = {
            "round": t,
            "incumbent": {
                "program": tree,
                "leaves": [{"leaf": i, "fields": fields} for i, fields in enumerate(leaves_of(tree))],
                "size": complexity(tree),
            },
            "donors": [
                {"donor": i, "program": self.ev.program(pid),
                 "mean_tardiness_minutes": _round(self.population[pid], 3)}
                for i, pid in enumerate(donors)
            ],
            "evidence": evidence,
            "history": edit_history(self.history, resolved=self.s["resolved"],
                                    rounds=self.s["history_rounds"]),
        }
        caps = self.s["caps"]
        if self.s["agents"] == "dual":
            reply, problem = self.run.ask(f"r{t:03d}-diagnosis", "diagnosis", text["diagnosis"],
                                          packet, caps["diagnosis"])
            hypothesis = reply.get("hypothesis")
            if not isinstance(hypothesis, str) or not hypothesis.strip():
                hypothesis, problem = None, problem or "no hypothesis in the reply"
            notes.update(hypothesis=hypothesis and hypothesis.strip()[:600], diagnosis_problem=problem)
            packet["hypothesis"] = notes["hypothesis"]
        instruction = text["design"] + ("\n" + text["condition"] if self.s["conditional"] else "")
        packet["slots"] = slots
        reply, problem = self.run.ask(f"r{t:03d}-design", "design", instruction, packet, caps["design"])
        notes["design_problem"] = problem
        self.collect(reply, slots, tree, donors, edits, errors)
        notes["design_errors"] = {str(k): v for k, v in sorted(errors.items())}
        if errors and self.run.can_ask():
            failing = [slot | {"error": errors[slot["slot"]]} for slot in slots if slot["slot"] in errors]
            repair = {**packet, "slots": failing}
            reply, problem = self.run.ask(f"r{t:03d}-repair", "repair",
                                          instruction + "\n" + text["repair"], repair, caps["repair"])
            notes["repair_problem"] = problem
            self.collect(reply, failing, tree, donors, edits, errors)
            notes["repair_errors"] = {str(k): v for k, v in sorted(errors.items())}
        return edits, notes

    # -- comparison -----------------------------------------------------

    def children(self, edits, start):
        """Children of the compiled edits, with the stratum of every conditional child."""
        tree = self.ev.program(self.incumbent)
        out = []
        for slot, (_, twins) in sorted(edits.items()):
            u = self.ev.key(twins.u)
            unconditional = None
            if self.s["unconditional"] or twins.h is None:
                unconditional = Child(slot, "unconditional", u, (self.incumbent,))
                out.append(unconditional)
            if twins.h is None:
                continue
            h = self.ev.key(twins.h)
            if h in (u, self.incumbent):
                continue  # the condition is constant: H is U or the incumbent
            reached = positive = 0
            stratum = []
            for spec in self.rotation(start):
                r, p = coverage(tree, twins.target, twins.condition, self.ev.log(self.incumbent, spec))
                reached, positive = reached + r, positive + p
                if p:
                    stratum.append(spec)
            child = Child(slot, "conditional", h, (self.incumbent, u), stratum,
                          len(stratum) / len(self.development))
            child.summary.update(
                switching_cases_share=_round(child.share),
                positive_events_share=_round(positive / reached) if reached else 0.0,
            )
            out.append(child)
        return out

    def measure(self, children, start, count):
        """Add ``count`` cases to every child, simulate, and update the estimates.

        Unconditional children are simulated first: a conditional child that
        selects the same leaves as its twin on a case takes the twin's result.
        """
        for kind in ("unconditional", "simplified", "conditional"):
            requests = []
            for child in children:
                if child.kind != kind:
                    continue
                seen = {spec["instance_id"] for spec in child.cases}
                if child.kind == "conditional" and self.s["coverage"]:
                    fresh = [spec for spec in child.stratum if spec["instance_id"] not in seen][:count]
                else:
                    fresh = [spec for spec in self.batch(start, count) if spec["instance_id"] not in seen]
                child.cases = child.cases + fresh
                requests.append((child.pid, fresh, child.relatives))
            if requests:
                self.ev.run(requests)
        for child in children:
            if not child.cases or not self.ev.valid(child.pid, child.cases):
                child.estimate = None
                child.stage = "invalid" if child.cases else "condition never positive"
                continue
            mean = float(np.mean(self.ev.differences(child.pid, self.incumbent, child.cases)))
            stratified = child.kind == "conditional" and self.s["coverage"]
            child.estimate = child.share * mean if stratified else mean
            child.summary.update(cases=len(child.cases), estimate_minutes=_round(child.estimate))

    @staticmethod
    def survivors(children, keep, *, strict=True):
        alive = [c for c in children if c.estimate is not None
                 and (c.estimate < 0 or (not strict and c.estimate <= 0))]
        alive.sort(key=lambda c: (c.estimate, c.slot, c.kind))
        return alive[:keep]

    def validate(self, child, *, strict=True):
        """Validation cases block by block. Returns True if the child qualifies.

        With ``strict`` a child must be better (negative difference and a
        significant sign-flip test); otherwise it must not be worse.
        """
        done = []
        blocks = self.v_blocks if self.s["sequential"] else self.v_blocks[: self.s["fixed"]["validation_blocks"]]
        for block in blocks:
            self.ev.run([(child.pid, block, child.relatives)])
            done += block
            if not self.ev.valid(child.pid, done):
                child.stage = "invalid"
                return False
            differences = self.ev.differences(child.pid, self.incumbent, done)
            total = sum(differences)
            # Cases in which the child equals the incumbent carry no information:
            # the comparison goes on while all differences are zero.
            futile = total > 0 or (strict and total == 0 and any(differences))
            if self.s["sequential"] and futile and len(done) < len(self.validation):
                child.stage = "stopped in validation"
                child.summary.update(validation_cases=len(done))
                return False
        differences = self.ev.differences(child.pid, self.incumbent, done)
        mean = float(np.mean(differences))
        child.summary.update(validation_cases=len(done), validation_difference_minutes=_round(mean))
        if not self.s["sequential"]:
            child.stage = "validated"
            return mean < 0 if strict else mean <= 0
        p = sign_flip_p(differences, seed_for(f"{child.pid}/{self.incumbent}"))
        child.summary.update(p_value=_round(p))
        child.stage = "validated"
        if strict:
            return mean < 0 and p <= self.s["promotion_alpha"]
        return mean <= 0

    def compare(self, children, start):
        """Stages of the paired comparison. Returns the qualified children, best first."""
        s = self.s
        for child in children:
            child.stage = "screened"
        if s["sequential"]:
            self.measure(children, start, s["screening"]["cases"])
            alive = self.survivors(children, s["screening"]["keep"])
            if s["refinement"]["cases"]:
                self.measure(alive, start + s["screening"]["cases"], s["refinement"]["cases"])
                for child in alive:
                    child.stage = "refined"
            finalists = self.survivors(alive, s["refinement"]["keep"])
        else:
            self.measure(children, start, s["fixed"]["short_cases"])
            finalists = self.survivors(children, s["fixed"]["finalists"])
        finalists.sort(key=lambda c: (c.kind != "unconditional", c.estimate))
        qualified = [child for child in finalists if self.validate(child)]
        for child in finalists:
            if child.stage == "validated" and all(
                self.ev.known(child.pid, spec) is not None for spec in self.validation
            ):
                # A fully validated child stays available as a crossover donor.
                self.population[child.pid] = self.ev.mean(child.pid, self.validation)
        qualified.sort(key=lambda c: (c.summary["validation_difference_minutes"], c.slot, c.kind))
        return qualified

    def simplify(self, start, children):
        """Replace one switch of the incumbent by a branch if that is not worse.

        The candidates are appended to ``children`` as they are created, so
        the round record keeps them when the simulation budget ends here.
        """
        tree = self.ev.program(self.incumbent)
        children += [
            Child(index, "simplified", self.ev.key(program), (self.incumbent,),
                  summary={"switch": index, "kept": branch, "leaves": complexity(program)["leaves"]})
            for index, branch, program in removals(tree)
        ]
        if not children:
            return
        count = self.s["screening"]["cases"] if self.s["sequential"] else self.s["fixed"]["short_cases"]
        self.measure(children, start, count)
        for child in children:
            if child.stage == "compiled":
                child.stage = "screened"
        alive = [c for c in children if c.estimate is not None and c.estimate <= 0]
        alive.sort(key=lambda c: (c.summary["leaves"], c.estimate, c.slot, c.summary["kept"]))
        for child in alive[:2]:
            if self.validate(child, strict=False):
                child.stage = "promoted"
                if self.adopt(child.pid, (self.incumbent,)):
                    break
                child.stage = "invalid"

    # -- rounds ---------------------------------------------------------

    def round(self, t):
        s = self.s
        start = self.cursor
        self.cursor += s["screening"]["cases"] + s["refinement"]["cases"] if s["sequential"] \
            else s["fixed"]["short_cases"]
        before = self.incumbent
        donors = self.donors()
        slots = self.slots(donors)
        edits, notes = self.design(t, slots, donors)
        children, simplified, stopped = [], [], None
        try:
            children = self.children(edits, start)
            for child in self.compare(children, start):
                twin = [c.pid for c in children if c.slot == child.slot and c.pid != child.pid]
                child.stage = "promoted"  # also the output if the budget ends during adoption
                if self.adopt(child.pid, (before, *twin)):
                    break
                child.stage = "invalid"
            if s["simplify_every"] and t % s["simplify_every"] == 0:
                self.simplify(start, simplified)
        except OutOfBudget:
            stopped = "simulation budget exhausted"
            for child in (*children, *simplified):
                if child.stage == "promoted" and child.pid != self.incumbent:
                    child.stage = "validated"
        entries = []
        for slot in slots:
            number = slot["slot"]
            entry = {"round": t, "slot": number, "operator": slot["operator"]}
            if number not in edits:
                entries.append({**entry, "outcome": "not compiled"})
                continue
            edit, twins = edits[number]
            entry.update(
                target=twins.target,
                changes=edit.get("changes", {}),
                idea=str(edit.get("idea", ""))[:300],
            )
            if twins.condition is not None:
                entry["condition"] = twins.condition
            outcome = "rejected"
            for child in children:
                if child.slot == number:
                    entry[child.kind] = {"program": child.pid, "stage": child.stage, **child.summary}
                    if child.stage == "promoted":
                        outcome = f"{child.kind} child promoted"
            entries.append({**entry, "outcome": outcome})
        self.history += entries
        keep = sorted((mean, pid) for pid, mean in self.population.items())
        keep = {pid for _, pid in keep[: s["population"]]} | {self.incumbent}
        self.population = {pid: mean for pid, mean in self.population.items() if pid in keep}
        return self.run.record(f"round-{t:03d}", {
            "round": t,
            "incumbent_before": before,
            "incumbent_after": self.incumbent,
            "incumbent_mean_tardiness": self.population[self.incumbent],
            "slots": slots,
            "design": notes,
            "edits": entries,
            "simplification": [
                {"program": c.pid, "stage": c.stage, **c.summary} for c in simplified
            ],
            "population": dict(sorted(self.population.items())),
            "usage": self.run.usage(),
            "episodes": dict(self.ev.episodes),
            "stopped": stopped,
        })

    def execute(self):
        s = self.s
        t, reason = 0, None
        try:
            if not self.adopt(self.ev.key(SEED)):
                raise ValueError("the public starting program failed on a design-time case")
        except OutOfBudget:
            if not hasattr(self, "incumbent"):
                raise ValueError("the simulation budget does not cover the public starting program") from None
            reason = "simulation budget exhausted"
        calls = 0 if s["designer"] == "random" else (2 if s["agents"] == "dual" else 1)
        while reason is None:
            if s.get("rounds") and t >= s["rounds"]:
                reason = "round limit reached"
            elif calls and not self.run.can_ask(calls):
                reason = "language-model budget exhausted"
            else:
                t += 1
                try:
                    reason = self.round(t)["stopped"]
                except BudgetExhausted:
                    t -= 1
                    reason = "language-model budget exhausted"
        return self.run.finish(
            self.incumbent,
            rounds=t,
            stopped=reason,
            validation_mean_tardiness=self.population[self.incumbent],
            promotions=sum(1 for a, b in zip(self.run.trajectory, self.run.trajectory[1:])
                           if a["program"] != b["program"]),
        )


def run(context):
    """Execute a PCE design run (or one of its ablations) to completion."""
    try:
        return PCE(context).execute()
    finally:
        context.evaluator.close()
