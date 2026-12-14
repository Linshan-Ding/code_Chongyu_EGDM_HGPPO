"""Check the old capability gap and the method-independent reference menus."""

import pytest

from pce2.fairness import replacements
from pce2.policy import Responsive
from pce2.shared_space import SharedSpace
from rhca.config import project
from rhca.dsl.shop import joint_action
from rhca.episode import instance
from rhca.sim.env import AssemblyEnv
from rhca.sim.masks import validate_composite_action
from rhca.study import benchmark


def test_count_same_event_same_role_only():
    initial = ([0, 1, 2], [0, 1, 2])
    actions = [
        [1, [[0, -1], [1, 0]], [], []],
        [1, [], [[2, -1]], []],
        [1, [[2, 1]], [[1, 2]], []],
        [1, [], [[0, -1], [1, 0]], []],
    ]
    result = replacements(initial, actions)
    assert result["worker"] == result["robot"] == 1
    assert result["explicit"] == 2
    assert result["detachments"] == 3
    assert initial[0] == [0, 1, 2]


def example():
    spec = next(
        s
        for s in benchmark.panel("development")
        if s["instance_id"] == "development-S-D1-090-050-03"
    )
    env = AssemblyEnv(project())
    env.reset(instance(spec)[0])
    policy = Responsive({})
    policy.reset(env)
    env.step(policy.act(env))
    return env, policy.act(env)


def test_original_target_filter_excludes_legal_same_event_replacement():
    env, action = example()
    old, new = action.worker_assignments
    assert (old.resource_id, old.target_cell, new.resource_id, new.target_cell) == (
        1,
        -1,
        0,
        3,
    )
    assert validate_composite_action(env.sim, action)
    targets = next(
        item.target_cells
        for item in env.candidates().worker
        if item.resource_id == new.resource_id
    )
    assert new.target_cell not in targets
    assert env._last_state.cells[new.target_cell].configured_worker == old.resource_id


def test_shared_menu_includes_replacement_for_all_or_for_none():
    env, _ = example()
    repl = (("worker", 1, -1), ("worker", 0, 3))
    on = SharedSpace(True)
    off = SharedSpace(False)
    full = on.layouts(env)
    limited = off.layouts(env)
    assert repl in full and repl not in limited
    assert len(set(full)) == len(full)
    assert tuple(m for m in full if all(dest >= 0 for _, _, dest in m)) == limited
    assert () in limited and all(len(m) <= 2 for m in full)
    assert all(m != repl[::-1] for m in full)
    with pytest.raises(ValueError, match="Layout"):
        off.decide(env, lambda state, menu: repl, lambda *args: None)
    observed = []

    def choose(state, menu):
        observed.append(menu)
        return repl

    for index in (0, -1):

        def dispatch(state, moves, prefix, options, index=index):
            return options[index][0]

        action = on.decide(env, choose, dispatch)
        assert validate_composite_action(env.sim, action)
    assert observed == [full, full]
    with pytest.raises(ValueError, match="Start"):
        on.decide(env, choose, lambda *args: None)


def test_shared_space_respects_gate_both_roles_and_sequential_starts():
    env = AssemblyEnv(project())
    env.reset(instance(benchmark.panel("development")[0])[0])
    policy = Responsive({})
    policy.reset(env)
    space = SharedSpace(True)
    assert not env.candidates().reconfigure_feasible
    assert space.layouts(env) == ((),)
    for _ in range(2):
        env.step(policy.act(env))
    menu = space.layouts(env)
    assert {m[0][0] for m in menu if m and m[0][-1] == -1} == {"worker", "robot"}
    assert any(len(m) == 2 and all(step[-1] >= 0 for step in m) for m in menu)
    for moves in menu:
        assert validate_composite_action(env.sim, joint_action(moves))
        action = space.decide(
            env,
            lambda state, available, pick=moves: pick,
            lambda state, picked, prefix, options: options[0][0],
        )
        assert validate_composite_action(env.sim, action)
