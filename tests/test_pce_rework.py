"""Independent revision tests. No provider access."""
import random

import pytest

from pce_rework import method
from pce_rework.panels import METHOD, OPPONENTS, case_sets, design_seed, fresh_panel
from pce_rework.study import CONTROL, decision
from rhca.dsl.canonical import complexity
from rhca.dsl.equivalence import selector
from rhca.dsl.program import SEED
from rhca.llm import ReplayClient, StubClient
from rhca.search.common import Run
from rhca.search.evaluation import Evaluator
from rhca.study import benchmark
from rhca.util import json_digest


def test_metadata_and_typed_fields():
    good, errors = method.proposals(SEED, {"edits": [
        dict(slot=0, operator="local", changes={"projection": {"starts": 4}}),
        dict(slot=1, operator="rewrite", changes={"width": 2}),
        dict(slot=2, changes={"arrivals": 1, "projection": {"arrivals": 1}}),
        dict(slot=3, changes={"layout": "scenario + 1"}),
        dict(slot=0, changes={"width": 4})]})
    assert list(good) == [0] and len(errors) == 4
    assert good[0]["projection"]["starts"] == 4


def test_unchanged_cases_and_fresh_seeds():
    panels = case_sets("formal", "r1") | case_sets("pilot", "r1")
    old = {c["seed"] for p in benchmark.REGISTERED for c in benchmark.panel(p)}
    old.update(c["seed"] for c in panels["confirmatory"])
    new = [c["seed"] for p in ["pilot", "holdout"] for c in panels[p]]
    assert len(set(new)) == 216 and old.isdisjoint(new)
    assert fresh_panel("holdout", "r1") == fresh_panel("holdout", "r2")
    assert fresh_panel("pilot", "r1") != fresh_panel("pilot", "r2")
    assert len({design_seed(p, "r1", i) for p, n in (("pilot", 5), ("formal", 10)) for i in range(n)}) == 15
    screens = method.blocks(benchmark.panel("development"), random.Random(45))
    assert len(screens) == 4 and len({c["seed"] for s in screens for c in s}) == 144
    assert all(len({c["instance_id"].rsplit("-", 1)[0] for c in s}) == 36 for s in screens)


def test_approval_is_strict():
    data = {m: [[10.] * 72 for _ in range(10)] for m in OPPONENTS}
    data[CONTROL] = [[8.] * 72 for _ in range(5)]
    for rows, passed in (([9, 9, 9, 10, 10], True), ([8, 8, 10, 10, 10], False),
                         ([9, 9, 9, 10, 13], False)):
        data[METHOD] = [[z] * 72 for z in rows]
        assert decision(data)["passed"] is passed
    data[METHOD].pop()
    with pytest.raises(ValueError):
        decision(data)


def test_portfolio_guard_and_complexity(tmp_path):
    ev = Evaluator(tmp_path, 400000)
    ids = [ev.key(a) for a in method.anchors()]
    choices = method.mix(ev, ids[0], dict(zip(method.SIZES, ids[1:4])))
    assert 0 < len(choices) <= 11
    for pid in choices:
        program = ev.program(pid)
        assert complexity(program)["leaves"] <= 3
        selector(program)((1.7, 1.3, 1.5, 6, 10, 0, 0, 0, 0, 0))
    assert not method.accept(-1, 0, [0, 0, 0])
    assert not method.accept(-1, -1, [0, 0, 0.3])
    assert method.accept(-0.2, -0.1, [-0.2, -0.2, 0.1])


def test_sealed_design_with_synthetic_objective(tmp_path, monkeypatch):
    def simulate(job):
        _, spec, program = job
        return {"z": int(json_digest([program, spec["seed"]])[:5], 16) / 100000, "events": 3}
    monkeypatch.setattr("rhca.search.evaluation._episode", simulate)
    monkeypatch.setattr(Evaluator, "_derive", lambda *a: None)
    stub = StubClient({"designer": lambda packet, rng: {"edits": [
        dict(slot=i, operator="local", changes={"margin": rng.random()}) for i in range(4)]}})
    cases = {p:benchmark.panel(p) for p in ("development", "validation")}
    budget = dict(calls=80, output_tokens=3200000, simulated_orders=400000)
    def fit(client):
        ctx = Run(tmp_path, METHOD, {}, 97, budget, client, Evaluator(tmp_path, 400000), cases)
        return method.design(ctx)
    first = fit(stub)
    assert first["calls"] == 16 and first["valid_edits"] == 64
    assert first["ledger"]["simulated_orders"] <= 356592
    assert first == fit(ReplayClient(stub.identity()))
