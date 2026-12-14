"""The public policy, active cohorts and retrospective gate work offline."""

import json

import pytest

from pce2.panels import CONTROLS
from pce2.panels import METHOD as ARCHIVED
from pce2.policy import DEFAULT, Responsive
from pce2.study import OFF
from pce_current import MainPolicy
from pce_current.policy import DEPLOYMENT, METHOD, disabled, load_policy
from pce_current.results import audited_actions, check_previous, panels, pilot_gate
from pce_current.supplement import check_trajectory
from rhca.config import project
from rhca.episode import OBJECTIVE, instance
from rhca.sim.env import AssemblyEnv
from rhca.study import benchmark
from rhca.util import json_digest, read_json


def test_both_switches_are_fixed_without_changing_the_archive():
    original = {"kernel": "reference", "r2": DEFAULT | {"wait": 0.7}}
    active = disabled(original)
    assert METHOD not in (OFF, ARCHIVED)
    assert original["r2"]["replace"] is True and original["r2"]["wait"] == 0.7
    assert active == original | {"r2": original["r2"] | {"replace": False, "wait": 0.0}}
    assert disabled(active) == active


def test_published_deployment_is_nonreplacing_and_does_not_wait(tmp_path):
    settings = load_policy(DEPLOYMENT)
    assert MainPolicy().initial == settings
    assert settings["replace"] is False and settings["wait"] == 0
    record = read_json(DEPLOYMENT)
    assert record["index"] == 4
    stale = tmp_path / "tampered.json"
    record["policy"]["r2"]["width"] += 1
    stale.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="verified"):
        load_policy(stale)
    record = read_json(DEPLOYMENT)
    record["method"] = OFF
    stale.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="verified"):
        load_policy(stale)


@pytest.mark.parametrize(
    "setting",
    [{"replace": True}, {"wait": 0.7}, {"wait": -1.0}, {"wait": None}, {"wait": False}],
)
def test_forbidden_switches_rejected_at_load_construction_and_dispatch(
    tmp_path, setting
):
    record = read_json(DEPLOYMENT)
    record["policy"]["r2"].update(setting)
    record["solver"] = json_digest(record["policy"])
    stale = tmp_path / "tampered.json"
    stale.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="disabled"):
        load_policy(stale)
    with pytest.raises(ValueError, match="disabled"):
        MainPolicy(setting)
    policy = MainPolicy()
    policy.initial.update(setting)
    with pytest.raises(ValueError, match="disabled"):
        policy.act(None)


def test_actions_match_sealed_disabled_variant_on_known_replacement_case():
    spec = next(
        s
        for s in benchmark.panel("development")
        if s["instance_id"] == "development-S-D1-090-050-03"
    )
    env = AssemblyEnv(project())
    env.reset(instance(spec)[0])
    policy = MainPolicy({})
    expected = Responsive(DEFAULT | {"replace": False})
    archived = Responsive(DEFAULT)
    for p in (policy, expected, archived):
        p.reset(env)
    env.step(archived.act(env))
    assert any(a.target_cell < 0 for a in archived.act(env).worker_assignments)
    for _ in range(12):
        action = policy.act(env)
        assert action == expected.act(env)
        assert all(
            a.target_cell >= 0
            for a in (*action.worker_assignments, *action.robot_assignments)
        )
        env.step(action)
    assert policy.counters["replacements"] == policy.counters["deferred"] == 0


def synthetic_pilot():
    cases = [
        {"part": "main", "scenario": "D1"},
        {"part": "stress", "scenario": "D4"},
        {"part": "unseen", "scenario": "D2"},
        {"part": "tight", "scenario": "D1"},
    ]
    groups = {
        m: [{"z": [10.0] * len(cases)} for _ in range(n)] for m, n in CONTROLS.items()
    }
    groups[METHOD] = [{"z": [9.0] * len(cases)} for _ in range(5)]
    return groups, cases


def test_gate_rechecks_both_conditions_and_requires_all_designs():
    groups, cases = synthetic_pilot()
    assert pilot_gate(panels(groups, cases))["passed"]
    for d4 in ([5, 5, 10, 10, 10], [9, 9, 9, 15, 15]):
        for row, value in zip(groups[METHOD], d4, strict=True):
            row["z"][1] = value
        gate = pilot_gate(panels(groups, cases))
        assert not gate["passed"] and not gate["criteria"]["d4"]
    groups[METHOD].pop()
    with pytest.raises(ValueError, match="five pilot"):
        pilot_gate(panels(groups, cases))


@pytest.mark.parametrize("other", [ARCHIVED, OFF, "no-wait-check"])
def test_other_variants_are_not_current_competitors(other):
    groups, cases = synthetic_pilot()
    with pytest.raises(ValueError, match="cohort"):
        panels(groups | {other: groups[METHOD]}, cases)
    groups[next(iter(CONTROLS))].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        panels(groups, cases)


def test_action_audit_uses_current_main_and_only_archived_controls(tmp_path):
    groups, cases = synthetic_pilot()
    for row in groups[METHOD]:
        row.update(deferred=[0] * len(cases), replacements=[0] * len(cases))
    proof = {"cases": cases}
    references = [
        {
            "method": m,
            "episodes": n * len(cases),
            "designs": n,
            "worker_replacements": 0,
            "robot_replacements": 0,
            "episodes_with_replacement": 0,
            "explicit_replacements": 0,
            "detachments": 0,
            "deferred_choices": None,
        }
        for m, n in CONTROLS.items()
    ]
    record = {
        "archive": "source",
        "formal": json_digest(proof),
        "counts": [
            *references,
            {"method": ARCHIVED},
            {"method": OFF, "deferred_choices": 10},
        ],
    }
    accepted = {"archive_sha256": "source"}
    folder = tmp_path / "fairness"
    folder.mkdir()
    path = folder / "audit.json"
    path.write_text(json.dumps(record))
    counts = {
        "episodes": 5 * len(cases),
        "reconfigurations": 4,
        "worker": 0,
        "robot": 0,
        "detachments": 0,
        "deferred": 0,
    }
    rows = audited_actions(tmp_path, accepted, proof, groups, counts)
    assert rows[:-1] == references
    assert rows[-1]["method"] == METHOD and rows[-1]["deferred_choices"] == 0
    for field in ("deferred", "worker", "robot", "detachments"):
        with pytest.raises(ValueError, match="Forbidden"):
            audited_actions(tmp_path, accepted, proof, groups, counts | {field: 1})
    references[0]["robot_replacements"] = 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="forbidden"):
        audited_actions(tmp_path, accepted, proof, groups, counts)


def test_witness_rejects_waiting_and_unreported_replacement():
    spec = benchmark.panel("development")[0]
    desc = read_json(DEPLOYMENT)["policy"]
    count = len(instance(spec)[0].orders)
    row = {
        "case": spec["instance_id"],
        "orders": count,
        "z": 0.0,
        "events": 1,
        "identity": json_digest([spec, desc, OBJECTIVE]),
        "solver": json_digest(desc),
        "replacements": 0,
        "deferred": 0,
    }
    data = {
        "row": row,
        "orders": [[i, 2, 1, 0] for i in range(count)],
        "actions": [[0, [], [], []]],
    }
    initial = ([0, 1], [0, 1])
    assert check_trajectory(data, spec, desc, initial)["episodes"] == 1
    row["deferred"] = 1
    with pytest.raises(ValueError, match="waiting"):
        check_trajectory(data, spec, desc, initial)
    row["deferred"] = 0
    data["actions"] = [[1, [[0, 2], [1, 0]], [], []]]
    with pytest.raises(ValueError, match="Replacement"):
        check_trajectory(data, spec, desc, initial)


def test_cannot_substitute_a_different_archived_result():
    groups, cases = synthetic_pilot()
    current = panels(groups, cases)
    prior = json.loads(json.dumps(current))
    for block in prior.values():
        block["scores"][OFF] = block["scores"].pop(METHOD)
    check_previous(current, prior)
    prior["d4"]["scores"][OFF]["mean"] += 1
    with pytest.raises(ValueError, match="archived"):
        check_previous(current, prior)
