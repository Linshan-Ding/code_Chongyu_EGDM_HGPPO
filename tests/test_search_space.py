"""Typed design space, evidence packets and the method registry."""

import random

import pytest

from rhca.dsl.canonical import canonical
from rhca.dsl.edits import compile_twins
from rhca.dsl.program import SEED
from rhca.episode import simulate
from rhca.search import method, methods
from rhca.search.evidence import edit_history, incumbent_evidence
from rhca.search.space import cuts_from, leaves_of, random_edit, random_program, read_program
from tests.conftest import tiny_cases


def test_read_program_accepts_what_a_model_writes():
    leaf = {**SEED, "width": 3}
    assert read_program(leaf)["generators"] == ["forecast", "visible", "urgent", "neighbors"]
    assert read_program({**SEED, "generators": ["visible", "neighbors"]})["generators"] == ["visible"]
    assert read_program({**SEED, "projection": {"starts": 4}})["projection"]["starts"] == 4
    same = {"switch": "late - 0.2", "then": dict(SEED), "else": dict(SEED)}
    assert read_program(same) == canonical(SEED)
    tree = {"switch": "late - 0.2", "then": {**SEED, "dispatch": "wspt"}, "else": dict(SEED)}
    assert read_program(tree)["switch"] == "late - 0.2"


@pytest.mark.parametrize("value, message", [
    ([], "JSON object"),
    ({"dispatch": "atc"}, "missing"),
    ({**SEED, "colour": 1}, "unknown: colour"),
    ({**SEED, "dispatch": "atc + nothing"}, "unknown numeric expression"),
    ({**SEED, "projection": {"depth": 3}}, "projection may set only"),
    ({"switch": "late", "then": dict(SEED)}, "exactly the fields"),
    ({**SEED, "width": 1, "pairs": True}, "pairs requires width"),
])
def test_read_program_explains_what_is_wrong(value, message):
    with pytest.raises(ValueError, match=message):
        read_program(value)


def test_random_edits_and_programs_are_valid():
    rng = random.Random(4)
    incumbent = canonical({"switch": "late - 0.2", "then": {**SEED, "dispatch": "wspt"}, "else": dict(SEED)})
    donor = read_program({**SEED, "width": 2, "margin": 0.1})
    compiled = 0
    for trial in range(120):
        operator = ("local", "crossover", "rewrite")[trial % 3]
        edit = random_edit(rng, {"slot": 0, "operator": operator}, incumbent, [donor])
        body = {k: v for k, v in edit.items() if k not in ("slot", "donor")}
        try:
            twins = compile_twins(incumbent, body, operator, donor=donor)
        except ValueError:
            continue
        compiled += 1
        assert canonical(twins.u) == twins.u and canonical(twins.h) == twins.h
    assert compiled > 90
    for _ in range(40):
        program = random_program(rng)
        assert canonical(program) == program
    assert [leaf["dispatch"] for leaf in leaves_of(incumbent)] == ["wspt", "atc"]


@pytest.fixture(scope="module")
def evidence():
    cases = tiny_cases("validation", 10)[:4]
    logs, values = [], []
    for spec in cases:
        row, _, _, log = simulate(spec, {"program": SEED})
        logs.append(log)
        values.append(row["z"])
    return cases, values, logs


def test_evidence_resolves_tardiness_by_state(evidence):
    cases, values, logs = evidence
    packet = incumbent_evidence(SEED, cases, values, logs)
    assert set(packet) == {"mean_tardiness_minutes", "by_case_class", "leaves", "state_features", "case_features"}
    assert packet["mean_tardiness_minutes"] == pytest.approx(sum(values) / 4, abs=1e-3)
    assert packet["leaves"] == [{"leaf": 0, "events_share": 1.0, "tardiness_share": 1.0}]
    assert set(packet["by_case_class"]) == {"size", "scenario", "load", "relocation"}
    for block in packet["state_features"].values():
        assert sum(r["events_share"] for r in block["ranges"]) == pytest.approx(1.0, abs=1e-3)
        assert sum(r["tardiness_share"] for r in block["ranges"]) == pytest.approx(1.0, abs=1e-3)
        quantiles = list(block["quantiles"].values())
        assert quantiles == sorted(quantiles)
    cuts = cuts_from(packet)
    assert cuts["backlog"] == tuple(sorted(set(packet["state_features"]["backlog"]["quantiles"].values())))
    # The score-only variant (ablation of K3) carries the mean alone.
    assert incumbent_evidence(SEED, cases, values, logs, resolved=False) == {
        "mean_tardiness_minutes": packet["mean_tardiness_minutes"]}


def test_edit_history_keeps_recent_rounds_and_hides_coverage_when_asked():
    child = {"program": "x", "stage": "screened", "estimate_minutes": -0.2, "cases": 4,
             "switching_cases_share": 0.5, "positive_events_share": 0.3}
    entries = [{"round": t, "slot": 0, "operator": "local", "target": 0, "changes": {"margin": 0.1},
                "idea": "", "outcome": "rejected", "condition": "late - 0.2",
                "unconditional": {"program": "y", "stage": "screened", "estimate_minutes": 0.1},
                "conditional": child} for t in range(1, 8)]
    recent = edit_history(entries, rounds=3)
    assert [e["round"] for e in recent] == [5, 6, 7]
    assert recent[0]["conditional"] == {"stage": "screened", "estimate_minutes": -0.2,
                                        "switching_cases_share": 0.5, "positive_events_share": 0.3}
    plain = edit_history(entries, resolved=False, rounds=3)
    assert plain[0]["conditional"] == {"stage": "screened", "estimate_minutes": -0.2}
    assert "program" not in recent[0]["unconditional"]


def test_registered_methods_resolve():
    names = methods()
    assert names[0] == "pce" and len(names) == len(set(names))
    base = method("pce")
    assert base["role"] == "primary" and base["uses_llm"] and base["llm"] == {}
    switches = {"pce-u-only": ("conditional", False), "pce-fixed": ("sequential", False),
                "pce-random-cases": ("coverage", False), "pce-score-only": ("resolved", False),
                "pce-h-only": ("unconditional", False), "pce-single-agent": ("agents", "single"),
                "pce-population-1": ("population", 1), "random-edits": ("designer", "random")}
    for name, (key, value) in switches.items():
        entry = method(name)
        changed = {k for k in base["settings"] if entry["settings"][k] != base["settings"][k]}
        assert changed == {key} and entry["settings"][key] == value
        assert entry["algorithm"] == "pce"
    assert [n for n in names if method(n)["role"] == "ablation"] == [
        "pce-u-only", "pce-fixed", "pce-random-cases", "pce-score-only"]
    assert method("pce-high-effort")["llm"] == {"reasoning_effort": "high"}
    assert method("pce-high-effort")["settings"] == base["settings"]
    # Every method that uses a language model has the same budget.
    budgets = {tuple(sorted(method(n)["budget"].items())) for n in names if method(n)["uses_llm"]}
    assert len(budgets) == 1
    for name in ("gphh", "random-edits"):
        assert method(name)["budget"]["calls"] == 0 and method(name)["budget"]["output_tokens"] == 0
        assert method(name)["budget"]["simulated_orders"] == base["budget"]["simulated_orders"]
    assert method("gphh-10x")["budget"]["simulated_orders"] == 10 * base["budget"]["simulated_orders"]
    with pytest.raises(KeyError):
        method("unknown")
