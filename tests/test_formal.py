import json
from collections import Counter

import pytest

from agent.formal.assessment import stats
from agent.formal.protocol import METHODS, PRIMARY, avg_tardiness, register
from agent.formal.simulation import (
    descriptor,
    measure,
    packed_read,
    packed_write,
    prefix_equal,
    replay,
    witness_path,
)
from agent.paper.evolution_policy import SEED
from agent.paper.storage import json_digest


def test_rolling_progress_cannot_observe_future_arrival_queue(tmp_path):
    from agent.baselines.optimization import ensure_progress_action
    from agent.formal.simulation import configuration, instance
    from agent.paper.resource_features import rule_config
    from environment.env import AssemblyEnv
    from environment.state import CompositeAction

    reg = register(tmp_path, "smoke")
    options, settings = configuration()
    env = AssemblyEnv(settings)
    env.reset(instance(reg["panels"]["scale-check"][0])[0])
    proposal = CompositeAction.keep()
    assert len(env.sim.events) and any(not o.completed for o in env._last_state.orders)
    with_future = ensure_progress_action(env, rule_config(options), proposal)
    env.sim.events.clear()
    without_future = ensure_progress_action(env, rule_config(options), proposal)
    assert with_future == without_future and with_future != proposal


def test_fresh_balanced_protocol_and_resume(tmp_path):
    reg = register(tmp_path, "formal")
    assert reg == register(tmp_path, "formal")
    assert tuple(reg["methods"]) == METHODS and len(METHODS) == 11
    assert reg["seeds"] == [101, 211, 307]
    assert reg["rounds"] == 30
    panels = reg["panels"]
    all_cases = [c for group in panels.values() for c in group]
    assert (
        len(all_cases)
        == len({c["seed"] for c in all_cases})
        == len({c["instance_id"] for c in all_cases})
    )
    for name, reps in (("selection", 4), ("blind", 8)):
        assert Counter(Counter(c["cell"] for c in panels[name]).values()) == {reps: 36}
    assert Counter(
        c["parameters"]["instance_parameters"]["J"] for c in panels["transfer"]
    ) == {50: 24, 100: 24}
    with pytest.raises(ValueError, match="Immutable"):
        register(tmp_path, "smoke")


def test_case_equal_raw_minutes_and_ties():
    rows = []
    for i, (label, a, b, c) in enumerate(
        [("S", 0.0, 0.0, 4.0), ("M", 9.0, 7.0, 9.0), ("L", 100.0, 104.0, 101.0)]
    ):
        for method, z in ((PRIMARY, a), ("adaptive", b), ("eoh", c)):
            rows.append(
                dict(
                    method=method,
                    case=f"c{i}",
                    size=label,
                    cell=label,
                    mean_tardiness=z,
                    p95_ms=2.0,
                    decision_ms=3.0,
                )
            )
    table = {r["method"]: r for r in stats(rows)}
    assert table[PRIMARY]["mean_tardiness"] == pytest.approx(109 / 3)
    assert table[PRIMARY]["case_best"] == 2 and table["adaptive"]["case_best"] == 2
    assert table["adaptive"]["primary_minus_method"] == pytest.approx(-2 / 3)
    with pytest.raises(ValueError):
        stats(rows[:-1])
    assert avg_tardiness([[0, 2, 1, 0], [1, 2, 10, 8]]) == 4.0
    with pytest.raises(ValueError):
        avg_tardiness([[0, 2, 3, 0]])


def test_schedule_replay_and_future_visibility(tmp_path):
    reg = register(tmp_path, "smoke")
    d = descriptor(SEED)
    c = reg["panels"]["selection"][0]
    rows = measure(tmp_path, None, [d], [c])
    key = json_digest(d)
    assert replay((tmp_path, c, d)) == rows[key][0]
    assert prefix_equal(tmp_path, d, c) > 0
    p = witness_path(tmp_path, key, c["instance_id"])
    a = packed_read(p)
    a["orders"][0][-1] += 1
    packed_write(p, a)
    with pytest.raises(ValueError, match="schedule"):
        replay((tmp_path, c, d))
    with pytest.raises(FileNotFoundError):
        measure(tmp_path, None, [d], reg["panels"]["blind"])


def test_outer_ablation_changes_only_condition_execution():
    from agent.formal.outer import DEFAULT_WORKFLOW, resolve_outer

    edits = [
        {
            "field": "parent_rule",
            "value": "newest",
            "when": {"metric": "round", "op": "gt", "value": 2},
        },
        {
            "field": "parent_rule",
            "value": "recent-best",
            "when": {"metric": "round", "op": "le", "value": -1},
        },
    ]
    ans = dict(
        request_hash="x",
        provenance={"model": "test"},
        plan={"hypothesis": "Test order.", "edits": edits},
    )
    main = resolve_outer(ans, DEFAULT_WORKFLOW, {"round": 1}, "always")
    alt = resolve_outer(ans, DEFAULT_WORKFLOW, {"round": 1}, "adaptive")
    assert main["active"]["parent_rule"] == "recent-best"
    assert alt["active"]["parent_rule"] == DEFAULT_WORKFLOW["parent_rule"]


def test_native_https_fallback_must_finish_without_using_tools():
    from agent.formal.native import read_turn

    events = [
        {"type": "thread.started", "thread_id": "authenticated-test"},
        {
            "type": "item.completed",
            "item": {
                "type": "error",
                "message": "Falling back from WebSockets to HTTPS transport. request timed out",
            },
        },
        {"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}},
        {"type": "turn.completed", "usage": {"output_tokens": 2}},
    ]

    def parse(sequence):
        return read_turn("\n".join(json.dumps(x) for x in sequence))

    session, answer, usage, completed, _, notices = parse(events)
    assert session == "authenticated-test" and answer == "{}" and completed
    assert usage["output_tokens"] == 2 and len(notices) == 1
    assert not parse(events[:-1])[3]
    with pytest.raises(RuntimeError, match="command_execution"):
        parse(
            [
                *events[:2],
                {"type": "item.started", "item": {"type": "command_execution"}},
                *events[2:],
            ]
        )
