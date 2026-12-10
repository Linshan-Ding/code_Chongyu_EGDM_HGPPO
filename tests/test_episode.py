"""Episodes: determinism, feasibility checks, cached witnesses, replay and causality."""

import pytest

from rhca.config import project
import rhca.episode as episode_module
from rhca.dsl.program import SEED
from rhca.episode import episode_log, instance, prefix_equal, replay, run_episode, simulate
from rhca.sim.env import AssemblyEnv
from rhca.sim.masks import InvalidActionError
from rhca.sim.state import CompositeAction, ScheduleAssignment
from rhca.util import packed_read
from tests.conftest import make_spec, v1_spec

URGENT = {"rule": "Urgent-ATC", "parameters": {"atc_k": 1.0}, "seed": 0}
PERIODIC = {"rule": "Periodic-ATC", "parameters": {"period_minutes": 20.0, "atc_k": 1.0}, "seed": 0}
ALNS = {"rule": "RH-ALNS", "parameters": {"alns_iterations": 20, "alns_moves": 2}, "seed": 457}
LOOKAHEAD = {
    "program": {
        "switch": "queue - 1",
        "then": {
            **SEED,
            "generators": ["weighted_forecast", "urgent", "neighbors"],
            "width": 3,
            "dispatch": "atc - 0.2 * relp",
            "projection": {"arrivals": 2, "starts": 2, "buffer": 0.1},
        },
        "else": SEED,
    }
}


@pytest.mark.parametrize("desc", [URGENT, PERIODIC, ALNS, LOOKAHEAD])
def test_repeated_simulation_is_identical(desc):
    spec = make_spec("S", "D3", 0.9, seed=11)
    first, orders, actions, log = simulate(spec, desc)
    second, orders_again, actions_again, log_again = simulate(spec, desc)
    assert (first["z"], first["trace"]) == (second["z"], second["trace"])
    assert orders == orders_again and actions == actions_again and log == log_again
    assert (log is None) == ("rule" in desc)
    assert first["orders"] == 35 and 0.0 <= first["tardy"] <= 1.0


def test_alns_seed_changes_the_search_but_not_feasibility():
    spec = make_spec("S", "D1", 0.9, seed=12)
    a = simulate(spec, ALNS)[0]
    b = simulate(spec, {**ALNS, "seed": 631})[0]
    assert a["solver"] != b["solver"]


def test_infeasible_start_is_rejected():
    case, _ = instance(make_spec("S", "D1", 0.8, seed=13))
    env = AssemblyEnv(project())
    state = env.reset(case)
    op = next(o for o in state.operations if o.status.value == "READY")
    wrong = next(c for c in state.cells if c.stage != op.stage)
    with pytest.raises(InvalidActionError):
        env.step(CompositeAction.keep([ScheduleAssignment(op.operation_id, wrong.cell_id)]))


def test_witness_is_written_once_and_replays(tmp_path):
    spec = make_spec("S", "D4", 0.9, seed=14)
    row = run_episode(tmp_path, spec, URGENT)
    files = list((tmp_path / "episodes").rglob("*.json.gz"))
    assert len(files) == 1
    stamp = files[0].stat().st_mtime_ns
    assert run_episode(tmp_path, spec, URGENT) == row
    assert files[0].stat().st_mtime_ns == stamp
    assert replay(tmp_path, spec, URGENT) == row
    stored = packed_read(files[0])
    assert len(stored["orders"]) == 35 and len(stored["actions"]) == row["events"]


def test_replay_detects_a_tampered_witness(tmp_path):
    from rhca.util import packed_write

    spec = make_spec("S", "D1", 0.9, seed=15)
    run_episode(tmp_path, spec, URGENT)
    path = next((tmp_path / "episodes").rglob("*.json.gz"))
    stored = packed_read(path)
    stored["orders"][0][3] += 1.0
    packed_write(path, stored)
    with pytest.raises(ValueError):
        replay(tmp_path, spec, URGENT)


def test_program_witness_keeps_the_event_log(tmp_path):
    spec = v1_spec(0)
    row = run_episode(tmp_path, spec, LOOKAHEAD)
    log = episode_log(tmp_path, spec, LOOKAHEAD)
    assert len(log) == row["events"] == sum(row["usage"])
    assert replay(tmp_path, spec, LOOKAHEAD) == row


def test_failed_program_episode_is_recorded_as_invalid(tmp_path, monkeypatch):
    def broken(spec, desc):
        raise ValueError("Event limit exceeded")

    monkeypatch.setattr(episode_module, "simulate", broken)
    spec = make_spec("S", "D1", 0.9, seed=17)
    with pytest.raises(ValueError):
        run_episode(tmp_path, spec, LOOKAHEAD)
    row = run_episode(tmp_path, spec, LOOKAHEAD, allow_invalid=True)
    assert "Event limit" in row["invalid"] and "z" not in row
    with pytest.raises(ValueError):  # a failing rule baseline is never tolerated
        run_episode(tmp_path, spec, URGENT, allow_invalid=True)


@pytest.mark.parametrize("desc", [URGENT, PERIODIC, LOOKAHEAD])
def test_decisions_do_not_use_unreleased_orders(desc):
    assert prefix_equal(desc, make_spec("S", "D1", 0.9, seed=16)) > 5
    assert prefix_equal(desc, v1_spec(0)) > 5
