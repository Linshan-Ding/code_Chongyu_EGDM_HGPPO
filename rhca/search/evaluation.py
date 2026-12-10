"""Evaluation service of one design run.

Every simulation result of a design run is obtained through an ``Evaluator``:

  * an episode of a program on a case is simulated at most once; witnesses are
    cached under a root that several runs may share;
  * every episode that a run needs is charged to its simulation budget in
    *simulated orders* (the number of orders of the case). The unit does not
    depend on the machine, and the charge does not depend on what other runs
    left in the shared cache;
  * a result is derived without simulation, and without charge, when the
    program selects the same leaf as a relative at every event of the
    relative's episode on that case (exact equivalence, see
    rhca/dsl/equivalence.py). Only episodes that the run itself has obtained
    are used, so the ledger of a run is a function of the run alone.

The module also holds the paired statistics of the sequential comparison.
"""

from collections import OrderedDict
from pathlib import Path

import numpy as np

from rhca.dsl.canonical import canonical
from rhca.dsl.equivalence import agree
from rhca.episode import episode_log, run_episode
from rhca.util import json_digest, process_pool


class OutOfBudget(Exception):
    """The requested episodes do not fit into the remaining simulation budget."""


def orders_of(spec):
    return int(spec["parameters"]["instance_parameters"]["J"])


def _episode(job):
    root, spec, program = job
    row = run_episode(root, spec, {"program": program}, allow_invalid=True)
    if "invalid" in row:
        return {"invalid": row["invalid"]}
    return {"z": row["z"], "tardy": row["tardy"], "events": row["events"]}


class Evaluator:
    """Results of programs on cases for one design run, with a simulation ledger."""

    def __init__(self, root, limit, *, workers=1, log_cache=400):
        self.root = str(root)
        self.limit = int(limit)
        self.workers = max(1, int(workers))
        self.spent = 0
        self.saved = 0  # orders of the episodes obtained by exact equivalence
        self.episodes = {"simulated": 0, "derived": 0}
        self._rows = {}
        self._programs = {}
        self._logs = OrderedDict()
        self._log_cache = log_cache
        self._pool = None

    # -- identities -----------------------------------------------------

    def key(self, program):
        """Identity of a program (hash of its canonical form); the program is remembered."""
        program = canonical(program)
        pid = json_digest(program)
        self._programs.setdefault(pid, program)
        return pid

    def program(self, pid):
        return self._programs[pid]

    # -- episodes -------------------------------------------------------

    def known(self, pid, spec):
        return self._rows.get((pid, spec["instance_id"]))

    def log(self, pid, spec):
        """Event log of a known episode as a list of [time, accrual, *features]."""
        key = (pid, spec["instance_id"])
        if key not in self._rows or "z" not in self._rows[key]:
            raise KeyError("the run has no valid episode of this program on this case")
        if key in self._logs:
            self._logs.move_to_end(key)
            return self._logs[key].tolist()
        origin = self._rows[key].get("same_as", pid)
        array = np.asarray(
            episode_log(self.root, spec, {"program": self._programs[origin]}), dtype=float
        )
        self._logs[key] = array
        if len(self._logs) > self._log_cache:
            self._logs.popitem(last=False)
        return array.tolist()

    def _derive(self, pid, spec, relatives):
        """A known relative whose episode on the case this program reproduces, or None."""
        program = self._programs[pid]
        for other in relatives:
            row = self.known(other, spec)
            if other == pid or row is None or "z" not in row:
                continue
            if agree(self._programs[other], program, self.log(other, spec)):
                return other, row
        return None

    def plan(self, requests):
        """Split requests into derived results and episodes to simulate.

        ``requests`` is a list of (program id, cases, relative program ids).
        Returns (derived, jobs): derived maps (pid, case id) to a row, and
        jobs is a list of (pid, spec) without repetitions.
        """
        derived, jobs, seen = {}, [], set()
        for pid, cases, relatives in requests:
            for spec in cases:
                key = (pid, spec["instance_id"])
                if key in self._rows or key in seen:
                    continue
                seen.add(key)
                match = self._derive(pid, spec, relatives)
                if match is None:
                    jobs.append((pid, spec))
                else:
                    other, row = match
                    derived[key] = {**row, "source": "derived", "same_as": row.get("same_as", other)}
        return derived, jobs

    def cost(self, requests):
        """Simulated orders that ``run(requests)`` would charge."""
        return sum(orders_of(spec) for _, spec in self.plan(requests)[1])

    def affordable(self, requests):
        return self.spent + self.cost(requests) <= self.limit

    def run(self, requests):
        """Obtain all requested results; raises ``OutOfBudget`` without side effects."""
        derived, jobs = self.plan(requests)
        cost = sum(orders_of(spec) for _, spec in jobs)
        if self.spent + cost > self.limit:
            raise OutOfBudget(f"{cost} simulated orders needed, {self.limit - self.spent} left")
        payload = [(self.root, spec, self._programs[pid]) for pid, spec in jobs]
        if self.workers > 1 and len(payload) > 1:
            if self._pool is None:
                self._pool = process_pool(self.workers)
            rows = list(self._pool.map(_episode, payload, chunksize=1))
        else:
            rows = [_episode(job) for job in payload]
        for (pid, spec), row in zip(jobs, rows, strict=True):
            self._rows[pid, spec["instance_id"]] = {**row, "source": "simulated"}
        self._rows.update(derived)
        self.spent += cost
        size = {spec["instance_id"]: orders_of(spec) for _, cases, _ in requests for spec in cases}
        self.saved += sum(size[case] for _, case in derived)
        self.episodes["simulated"] += len(jobs)
        self.episodes["derived"] += len(derived)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    # -- results --------------------------------------------------------

    def z(self, pid, spec):
        """Mean tardiness of a known episode; None if the program failed on the case."""
        return self._rows[pid, spec["instance_id"]].get("z")

    def values(self, pid, cases):
        return [self.z(pid, spec) for spec in cases]

    def valid(self, pid, cases):
        return all(z is not None for z in self.values(pid, cases))

    def mean(self, pid, cases):
        values = self.values(pid, cases)
        return None if any(v is None for v in values) else float(np.mean(values))

    def differences(self, pid, reference, cases):
        """Paired differences (program minus reference) on cases known for both."""
        return [self.z(pid, spec) - self.z(reference, spec) for spec in cases]

    def programs_evaluated(self):
        """Number of distinct programs with at least one episode in this run."""
        return len({pid for pid, _ in self._rows})

    def ledger(self):
        return {"simulated_orders": self.spent, "limit": self.limit, **self.episodes,
                "derived_orders": self.saved}


def sign_flip_p(differences, seed=0, *, samples=19999, exact=18):
    """One-sided p-value of the paired sign-flip test for a negative mean difference.

    Zero differences carry no information and are left out. Up to ``exact``
    non-zero differences all sign patterns are enumerated; beyond that a
    seeded sample of patterns is used, with the usual +1 correction.
    """
    d = np.array([x for x in differences if x != 0.0], dtype=float)
    if d.size == 0:
        return 1.0
    observed = d.sum()
    tolerance = 1e-12 * np.abs(d).sum()
    if d.size <= exact:
        patterns = ((np.arange(2 ** d.size)[:, None] >> np.arange(d.size)) & 1) * 2 - 1
        return float(np.mean(patterns @ d <= observed + tolerance))
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, size=(samples, d.size), dtype=np.int8) * 2 - 1
    return float((1 + np.sum(signs @ d <= observed + tolerance)) / (samples + 1))


def balanced_blocks(cases, seed):
    """Split a panel into blocks that are balanced over its configurations.

    Cases are grouped by (size, load, relocation); every block takes one case
    of each group, and scenarios rotate over the groups so that a block mixes
    them evenly. The run seed permutes the groups and the order of the blocks.
    All cases are used exactly once.
    """
    rng = np.random.default_rng(seed)
    groups = {}
    for spec in cases:
        p = spec["parameters"]
        combo = (p["scale"], p["load_ratio"], p["relocation_multiplier"])
        groups.setdefault(combo, []).append(spec)
    names = sorted(groups)
    size = len(groups[names[0]])
    if any(len(groups[name]) != size for name in names):
        order = [cases[i] for i in rng.permutation(len(cases))]
        width = max(1, len(names))
        return [order[i:i + width] for i in range(0, len(order), width)]
    scenarios = sorted({spec["parameters"]["scenario"] for spec in cases})
    step = len(scenarios)
    names = [names[i] for i in rng.permutation(len(names))]
    for name in names:
        groups[name].sort(key=lambda spec: spec["instance_id"])
        if size % step == 0:
            # Sort by replicate, then scenario: consecutive items cover the scenarios.
            groups[name].sort(key=lambda spec: (spec["instance_id"].rsplit("-", 1)[-1],
                                                scenarios.index(spec["parameters"]["scenario"])))
    blocks = []
    for t in range(size):
        block = []
        for j, name in enumerate(names):
            if size % step == 0:
                index = (t // step) * step + (t + j) % step
            else:
                index = (t + j) % size
            block.append(groups[name][index])
        blocks.append(block)
    return [blocks[i] for i in rng.permutation(len(blocks))]
