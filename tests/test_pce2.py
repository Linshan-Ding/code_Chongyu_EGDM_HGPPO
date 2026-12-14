"""R2 contract tests use fixed input or generated syntax with synthetic costs."""

from pathlib import Path

import pytest

from pce2 import engine, panels, search, study
from pce2.policy import DEFAULT
from rhca.episode import replay
from rhca.llm import ReplayClient, StubClient
from rhca.study import benchmark, evaluation


def test_automatic_gate_includes_all_endpoints():
    cases = [evaluation.case_info(c) for c in panels.panels("pilot", "r2")]
    grouped = {
        m: [{"z": [10.0] * len(cases)} for _ in range(n)]
        for m, n in {
            **panels.CONTROLS,
            panels.METHOD: 5,
            study.OFF: 5,
            study.STATIC: 5,
        }.items()
    }

    def alter(values, endpoint):
        for i, row in enumerate(grouped[panels.METHOD]):
            for col in panels.mask(cases, endpoint):
                row["z"][col] = values[i]

    for key in panels.ENDPOINTS:
        alter([9] * 5, key)
    assert study.decision(grouped, cases)["passed"]
    alter([7, 7, 10, 10, 10], "generalisation")
    assert not study.decision(grouped, cases)["passed"]
    alter([9] * 5, "generalisation")
    alter([10] * 5, "d4")
    assert not study.decision(grouped, cases)["passed"]
    grouped[panels.METHOD].pop()
    with pytest.raises(ValueError):
        study.decision(grouped, cases)


def test_panels():
    ids = set()
    for phase, n in (("pilot", 1), ("formal", 2)):
        rows = panels.panels(phase, "r2")
        ids.update(r["seed"] for r in rows)
        cols = [evaluation.case_info(r) for r in rows]
        assert [len(panels.mask(cols, k)) for k in panels.ENDPOINTS] == [
            72 * n,
            48 * n,
            60 * n,
        ]
    assert len(ids) == 468
    assert panels.panels("formal", "r2") == panels.panels("formal", "r3")
    assert panels.panels("pilot", "r2") != panels.panels("pilot", "r3")


def test_proposal_restricted():
    reply = {
        "edits": [
            {"slot": 0, "changes": {"width": 6.5}},
            {"slot": 1, "changes": {"replace": False}},
            {"slot": 2, "changes": {"capacity": 1.2}},
            {"slot": 0, "changes": {"window": True}},
        ]
    }
    accepted, errors = search.propose(DEFAULT, reply)
    assert set(accepted) == {2} and len(errors) == 3 and accepted[2]["capacity"] == 1.2


def test_replay_real_actions(tmp_path):
    for s in benchmark.panel("development")[::47]:
        desc = {"r2": DEFAULT, "kernel": "fixed-test"}
        row = engine.episode((str(tmp_path), s, desc))
        assert row["z"] == replay(tmp_path, s, desc)["z"]
        assert engine.causal((s, desc)) > 0


def test_pipeline_with_synthetic_costs(tmp_path, monkeypatch):
    def fake(job):
        return {"z": job[2]["r2"]["capacity"]}

    monkeypatch.setattr(engine, "episode", fake)
    cases = {k: benchmark.panel(k) for k in ("development", "validation")}

    def proposals(packet, rng):
        return {
            "edits": [
                {"slot": i, "changes": {"capacity": rng.uniform(0.1, 2)}}
                for i in range(3)
            ]
        }

    model = StubClient({"designer": proposals})

    def run(c):
        ev = engine.Ledger(tmp_path, 400000, "test", 1)
        ctx = search.Context(
            Path(tmp_path),
            c,
            ev,
            cases,
            {"calls": 80, "output_tokens": 3200000, "simulated_orders": 400000},
            123,
            {"stage": "unit"},
        )
        return search.fit(ctx)

    actual = run(model)
    assert actual["model_candidates"] == 27
    assert actual["usage"]["calls"] == 9
    assert actual["usage"]["simulated_orders"] <= 165084
    assert actual == run(ReplayClient(model.identity()))
