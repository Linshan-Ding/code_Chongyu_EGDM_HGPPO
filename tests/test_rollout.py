"""The event-driven rollout returns exactly the values of the reference implementation."""

import pytest

import rhca.dsl.program as program_module
from rhca.dsl.program import SEED
from rhca.dsl.rollout import backlog_outcomes
from rhca.episode import simulate
from tests import oracle_rollout
from tests.conftest import make_spec

LEAVES = {
    "seed": SEED,
    "custom-dispatch": {**SEED, "dispatch": "atc + 0.3 * wspt - 0.2 * slack"},
    "neighbours-and-pairs": {
        **SEED,
        "generators": ["forecast", "visible", "urgent", "neighbors"],
        "width": 4,
        "pairs": True,
        "layout": "z + 0.1 * flow + 0.05 * moves",
    },
    "start-trials": {**SEED, "projection": {"arrivals": 2, "starts": 4, "buffer": 0.25}},
    "all-options": {
        **SEED,
        "generators": ["weighted_forecast", "urgent", "neighbors"],
        "width": 3,
        "dispatch": "wspt - slack",
        "projection": {"arrivals": 3, "starts": 2, "buffer": 0.1},
    },
}


class Checker:
    """Calls both implementations on every rollout of an episode and compares them."""

    def __init__(self):
        self.calls = self.layouts = self.with_prefix = self.with_forecast = 0

    def __call__(self, shop, state, layouts, atc_k, priority=None, *, prefixes=None,
                 forecast_jobs=(), due_buffer=0.0, jobs=None):
        outcomes = []
        for fn, extra in ((backlog_outcomes, {"jobs": jobs}), (oracle_rollout.backlog_outcomes, {})):
            try:
                outcomes.append(fn(shop, state, layouts, atc_k, priority, prefixes=prefixes,
                                   forecast_jobs=forecast_jobs, due_buffer=due_buffer, **extra))
            except ValueError as error:
                outcomes.append(str(error))
        assert outcomes[0] == outcomes[1]
        self.calls += 1
        self.layouts += len(layouts)
        self.with_prefix += prefixes is not None
        self.with_forecast += bool(forecast_jobs)
        if isinstance(outcomes[0], str):
            raise ValueError(outcomes[0])
        return outcomes[0]


@pytest.mark.parametrize("name", list(LEAVES))
def test_rollout_equals_reference_during_episodes(monkeypatch, golden, name):
    checker = Checker()
    monkeypatch.setattr(program_module, "backlog_outcomes", checker)
    overloaded = golden["instances"][0]["spec"]  # first-study definition: deep backlog
    for spec in (overloaded, make_spec("S", "D3", 0.9, 2.0, seed=11)):
        simulate(spec, {"program": LEAVES[name]})
    assert checker.calls > 30 and checker.layouts > checker.calls
    if "projection" in LEAVES[name]:
        assert checker.with_prefix and checker.with_forecast


def test_rollout_of_a_switch_tree_equals_reference(monkeypatch, golden):
    checker = Checker()
    monkeypatch.setattr(program_module, "backlog_outcomes", checker)
    tree = golden["programs"]["pce-incumbent-only/101"]["evolved"]
    spec = golden["instances"][9]["spec"]
    row = simulate(spec, {"program": tree})[0]
    assert checker.calls > 50
    assert sum(row["usage"]) == row["events"]
