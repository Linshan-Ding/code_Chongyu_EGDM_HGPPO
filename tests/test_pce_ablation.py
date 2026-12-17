"""Offline checks for the fixed action space and paired component comparisons."""

from copy import deepcopy

import pytest

from pce2 import policy
from pce2.panels import mask
from pce_ablation.design import SELECTIONS, selected
from rhca.util import read_json
from pce_ablation.analysis import exact_paired, matrices, report
from pce_ablation.policy import EDITS, POLICIES, VARIANTS, causal, settings, simulate
from pce_ablation.results import check_trial, load, replay
from pce_ablation.runner import TEST, inputs, original
from pce_current.policy import DEPLOYMENT, load_policy
from rhca.study import benchmark


@pytest.fixture(scope="module")
def context():
    return inputs()


def test_one_intervention_at_a_time_and_no_mutation():
    parent = load_policy(DEPLOYMENT)
    before = parent.copy()
    for arm, edit in EDITS.items():
        q = settings(arm, parent)
        assert {k: v for k, v in q.items() if v != parent[k]} == edit
        assert q["replace"] is False and q["wait"] == 0
        for forbidden in ({"replace": True}, {"wait": 0.5}):
            with pytest.raises(ValueError, match="disabled"):
                settings(arm, parent | forbidden)
    assert parent == before


def test_no_rollouts_in_both_decisions_and_parent_keeps_its_rollouts(monkeypatch):
    calls = []
    original_fn = policy.backlog_outcomes

    def counted(*args, **kwargs):
        calls.append("prefixes" in kwargs)
        return original_fn(*args, **kwargs)

    monkeypatch.setattr(policy, "backlog_outcomes", counted)
    p = load_policy(DEPLOYMENT)
    case = benchmark.panel("development")[0]
    simulate("A4", p, case)
    assert not calls
    simulate("A0", p, case)
    assert set(calls) == {False, True}
    assert POLICIES["A4"] is not POLICIES["A0"]


def test_four_components_and_random_search():
    assert VARIANTS == ("A1", "A2", "A3", "A4", "A5")
    assert EDITS == {
        "A0": {},
        "A1": {"forecast": 0},
        "A2": {"surge": 0.0},
        "A3": {"capacity": 0.0},
        "A4": {},
        "A5": {},
    }


def test_future_changed_without_changing_actions_and_a0_replays(context):
    data, panels, _ = context
    p, key = original(data, 0)
    block = data["panels"]["formal"]
    j = mask(block["cases"], "main")[0]
    case = panels["formal"][j]
    result = simulate("A0", p, case)["row"]
    assert result["trace"] == block["solvers"][key]["trace"][j]
    assert result["z"] == block["solvers"][key]["z"][j]
    for a in EDITS:
        assert causal(a, p, case) > 0


def test_masking_and_panel_identity(context):
    data, panels, _ = context
    cases = [case for key in TEST for case in panels[key]]
    assert len({case["seed"] for case in cases}) == len(cases) == 360
    assert len({case["instance_id"] for case in cases}) == (
        len(cases) - len(panels["generalisation"])
    )
    main, shifted = (
        set(mask(data["panels"]["formal"]["cases"], s))
        for s in ("main", "generalisation")
    )
    assert len(main) == len(shifted) == 96
    assert main.isdisjoint(shifted) and len(main | shifted) == 192
    key = original(data, 0)[1]
    saved = {p: data["panels"][p]["solvers"][key] for p in TEST}
    fixture = {"a0": key, "scores": {a: saved for a in EDITS if a != "A0"}}
    for endpoint, n in (("generalisation", 96), ("old-generalisation", 48)):
        z, labels = matrices([fixture], data, endpoint)
        assert len(labels) == n and z["A0"].shape == (1, n)


def test_exact_two_sided_sign_flips():
    assert exact_paired([0.0] * 10) == 1
    assert exact_paired([1.0] * 10) == exact_paired([-1.0] * 10) == 2 / 1024
    assert exact_paired([1.0, -1.0]) == 1
    assert exact_paired([1.0, 0.0, 2.0]) == 0.5


def test_complete_public_results_and_tables():
    records, study = load()
    assert len(records) == 10
    assert all(set(t["scores"]) == set(VARIANTS) for t in records)
    assert (
        sum(
            len(v["z"])
            for t in records
            for panels in t["scores"].values()
            for v in panels.values()
        )
        == 18000
    )
    first = deepcopy(records[0])
    first["scores"]["unknown"] = {}
    with pytest.raises(ValueError, match="variants"):
        check_trial(*study, 0, first)
    with pytest.raises(ValueError, match="fields"):
        check_trial(*study, 0, records[0] | {"extra": []})
    report(records, study)
    for arm in EDITS:
        replay(records, study, 0, arm, "tiny", 0)


def test_historical_ablation_cohorts_remain_available(context):
    data, _, _ = context
    counts = {
        "pce-u-only": 10,
        "pce-fixed": 10,
        "pce-random-cases": 10,
        "pce-score-only": 10,
        "pce-h-only": 5,
        "pce-single-agent": 5,
        "pce-population-1": 5,
        "pce-population-3": 5,
    }
    observations = 0
    for name in ("confirmatory", "generalisation", "tiny"):
        panel = data["panels"][name]
        for method, n in counts.items():
            runs = [r for r in panel["runs"] if r["method"] == method]
            assert [r["index"] for r in runs] == list(range(n))
            observations += sum(len(panel["solvers"][r["solver"]]["z"]) for r in runs)
    assert observations == 10080


@pytest.mark.slow
def test_paired_replays():
    """Recompute one case per arm, design and test panel."""
    records, study = load()
    for index in range(len(records)):
        for arm in EDITS:
            for panel in TEST:
                j = 32 + index if panel == "formal" else index
                replay(records, study, index, arm, panel, j)


def test_random_search_identity_and_charges(context):
    data, _, _ = context
    selections = read_json(SELECTIONS)
    assert sum(v["budget"]["candidates"] for v in selections) == 262
    assert sum(v["budget"]["finalists"] for v in selections) == 93
    for i, usage in enumerate(data["design_usage"]["formal"]):
        program = selected(i, usage)
        assert program != original(data, i)[0]
        assert program == selections[i]["program"]
        assert program["replace"] is False and program["wait"] == 0
        with pytest.raises(ValueError, match="budget"):
            selected(i, usage | {"simulated_orders": usage["simulated_orders"] + 1})
