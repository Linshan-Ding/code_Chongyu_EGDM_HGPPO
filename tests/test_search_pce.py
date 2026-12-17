"""Paired conditional evolution: comparison rules, switches, budgets, determinism and resume."""

import json
from types import SimpleNamespace

import pytest

from rhca.dsl.canonical import canonical
from rhca.llm import StubClient
from rhca.search import pce
from rhca.search.pce import PCE, Child
from rhca.search.stubs import responders
from tests.conftest import PCE_SETTINGS, make_run, tiny_panels


def records(run):
    return {path.name: json.loads(path.read_text()) for path in sorted((run.directory / "records").glob("*.json"))}


def spying_client(seen, label="spy"):
    table = responders()

    def spy(role):
        def respond(packet, rng):
            seen.append((role, packet))
            return table[role](packet, rng)
        return respond

    return StubClient({role: spy(role) for role in table}, label=label)


# -- comparison rules on scripted results ------------------------------------

class Scripted:
    """Stands in for the evaluator: results are given, nothing is simulated."""

    def __init__(self, table):
        self.table = table
        self.asked = []

    def run(self, requests):
        self.asked += [(pid, len(cases)) for pid, cases, _ in requests]

    def z(self, pid, spec):
        return self.table[pid][spec["instance_id"]]

    def values(self, pid, cases):
        return [self.z(pid, spec) for spec in cases]

    def valid(self, pid, cases):
        return all(v is not None for v in self.values(pid, cases))

    def differences(self, pid, reference, cases):
        return [self.z(pid, spec) - self.z(reference, spec) for spec in cases]


def scripted(changes, **settings):
    """A PCE object whose child "new" differs from the incumbent by ``changes`` per validation case."""
    cases = tiny_panels()
    order = [spec["instance_id"] for spec in cases["validation"]]
    table = {"old": dict.fromkeys(order, 10.0)}
    run = SimpleNamespace(evaluator=Scripted(table), settings={**PCE_SETTINGS, **settings}, cases=cases, seed=3)
    search = PCE(run)
    search.incumbent = "old"
    sequence = [spec["instance_id"] for block in search.v_blocks for spec in block]
    table["new"] = {name: 10.0 + (changes[i] if i < len(changes) else 0.0) for i, name in enumerate(sequence)}
    return search, Child(0, "unconditional", "new", ("old",))


def test_a_tie_keeps_the_incumbent():
    search, child = scripted([])
    assert not search.validate(child)
    # Equal results carry no information, so all blocks were read before the decision.
    assert child.stage == "validated" and child.summary["validation_cases"] == 12
    assert child.summary["validation_difference_minutes"] == 0.0 and child.summary["p_value"] == 1.0


def test_a_consistent_improvement_is_promoted():
    search, child = scripted([-1.0] * 12)
    assert search.validate(child)
    assert child.summary["p_value"] == pytest.approx(2 ** -12, abs=1e-4)
    assert child.summary["validation_difference_minutes"] == -1.0


def test_a_worse_first_block_stops_the_comparison():
    search, child = scripted([0.5, 0.0, 0.0, 0.0] + [-5.0] * 8)
    assert not search.validate(child)
    assert child.stage == "stopped in validation" and child.summary == {"validation_cases": 4}
    assert search.ev.asked == [("new", 4)]


def test_an_improvement_in_few_cases_is_not_enough():
    search, child = scripted([-3.0, -3.0])
    assert not search.validate(child)
    assert child.stage == "validated" and child.summary["p_value"] == 0.25
    assert child.summary["validation_difference_minutes"] == -0.5
    # With a looser level the same child qualifies.
    search, child = scripted([-3.0, -3.0], promotion_alpha=0.25)
    assert search.validate(child)


def test_simplification_needs_only_not_worse():
    search, child = scripted([])
    assert search.validate(child, strict=False)
    search, child = scripted([0.0, 0.0, 0.0, 0.0, 0.1])
    assert not search.validate(child, strict=False)
    assert child.stage == "stopped in validation"


def test_fixed_procedure_compares_means_on_its_blocks():
    search, child = scripted([-0.1, 0.0, 0.0, 0.0] + [9.0] * 8, sequential=False)
    assert search.validate(child)  # only the first block is read
    assert child.summary == {"validation_cases": 4, "validation_difference_minutes": -0.025}
    search, child = scripted([], sequential=False)
    assert not search.validate(child)


def test_survivors_need_a_negative_estimate():
    children = [Child(i, "unconditional", str(i), (), estimate=e) for i, e in enumerate((0.0, -0.3, None, -0.1, 0.2))]
    assert [c.pid for c in PCE.survivors(children, 5)] == ["1", "3"]
    assert [c.pid for c in PCE.survivors(children, 1)] == ["1"]
    assert [c.pid for c in PCE.survivors(children, 5, strict=False)] == ["1", "3", "0"]


# -- complete runs -----------------------------------------------------------

@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return tmp_path_factory.mktemp("pce")


@pytest.fixture(scope="module")
def reference(root):
    run = make_run(root / "x", "random", dict(PCE_SETTINGS))
    return run, pce.run(run)


def test_random_designer_run_completes(reference):
    run, result = reference
    assert result["status"] == "complete" and result["rounds"] == 3
    assert result["stopped"] == "round limit reached" and result["calls"] == 0
    assert canonical(result["program"]) == result["program"]
    # Rejected proposals after the last promotion still consume simulation budget.
    costs = [step["simulated_orders"] for step in result["trajectory"]]
    assert costs == sorted(costs)
    assert 0 < costs[-1] <= result["ledger"]["simulated_orders"] <= 60000
    assert result["trajectory"][-1]["program"] == result["program_id"]
    rounds = records(run)
    assert list(rounds) == ["round-001.json", "round-002.json", "round-003.json"]
    first = rounds["round-001.json"]
    assert [slot["operator"] for slot in first["slots"]] == ["local", "local", "local"]  # no donor yet
    for edit in first["edits"]:
        assert {"unconditional", "conditional"} & set(edit) or edit["outcome"] == "not compiled"
    assert rounds["round-002.json"]["simplification"] is not None
    assert result["validation_mean_tardiness"] <= first["incumbent_mean_tardiness"] + 1e-9 or result["promotions"] == 0


def test_same_seed_gives_the_same_run_on_a_fresh_cache(root, reference):
    run, result = reference
    other = make_run(root / "y", "random", dict(PCE_SETTINGS))
    assert pce.run(other) == result
    assert records(other) == records(run)
    different = pce.run(make_run(root / "x", "random-2", dict(PCE_SETTINGS), seed=4))
    assert different["trajectory"] != result["trajectory"] or different["program"] != result["program"]


def test_finished_run_can_be_executed_again(root, reference):
    _, result = reference
    assert pce.run(make_run(root / "x", "random", dict(PCE_SETTINGS))) == result
    with pytest.raises(ValueError, match="Immutable record changed"):
        make_run(root / "x", "random", dict(PCE_SETTINGS, edits=2))


def test_interrupted_run_continues_to_the_same_result(root, reference, monkeypatch):
    _, result = reference
    original = PCE.round

    def interrupted(self, t):
        if t == 2:
            raise KeyboardInterrupt
        return original(self, t)

    monkeypatch.setattr(PCE, "round", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pce.run(make_run(root / "z", "random", dict(PCE_SETTINGS)))
    monkeypatch.setattr(PCE, "round", original)
    assert pce.run(make_run(root / "z", "random", dict(PCE_SETTINGS))) == result


def test_simulation_budget_ends_the_run(root):
    settings = dict(PCE_SETTINGS, rounds=None)
    run = make_run(root / "x", "short", settings, orders=1500)
    result = pce.run(run)
    assert result["stopped"] == "simulation budget exhausted"
    assert result["ledger"]["simulated_orders"] <= 1500
    last = list(records(run).values())[-1]
    assert last["stopped"] == "simulation budget exhausted" and last["incumbent_after"] == result["program_id"]
    # The starting program alone needs 12 x 10 + 24 x 8 simulated orders.
    partial = pce.run(make_run(root / "x", "partial", settings, orders=200))
    assert partial["stopped"] == "simulation budget exhausted" and partial["rounds"] == 0
    with pytest.raises(ValueError, match="does not cover"):
        pce.run(make_run(root / "x", "nothing", settings, orders=100))


def test_language_model_budget_ends_the_run(root):
    seen = []
    run = make_run(root / "x", "llm", dict(PCE_SETTINGS, designer="llm", rounds=None),
                   client=spying_client(seen), calls=7)
    result = pce.run(run)
    assert result["stopped"] == "language-model budget exhausted"
    assert 6 <= result["calls"] <= 7 and result["truncated_calls"] == 0
    assert result["tokens"]["output_tokens_charged"] == result["tokens"]["completion_tokens"] > 0
    roles = [role for role, _ in seen]
    assert roles[:2] == ["diagnosis", "design"] and set(roles) <= {"diagnosis", "design", "repair"}
    diagnosis, design = seen[0][1], seen[1][1]
    assert set(diagnosis["evidence"]) == {"mean_tardiness_minutes", "by_case_class", "leaves",
                                          "state_features", "case_features"}
    assert "slots" not in diagnosis and len(design["slots"]) == 3
    assert design["hypothesis"].startswith("Most tardiness accrues")
    names = sorted(path.name for path in (run.directory / "calls").iterdir())
    assert names[:2] == ["r001-design", "r001-diagnosis"]
    request = json.loads((run.directory / "calls" / "r001-design" / "request.json").read_text())
    system = request["messages"][0]["content"]
    assert system.startswith("# Task") and "# Cases" in system and "Condition. Every edit also has" in system
    assert request["context"] == {"method": "llm", "seed": 3, "call": "r001-design"}
    # A second execution reads the sealed answers and asks nothing.
    count = len(seen)
    assert pce.run(make_run(root / "x", "llm", dict(PCE_SETTINGS, designer="llm", rounds=None),
                            client=spying_client(seen), calls=7)) == result
    assert len(seen) == count


@pytest.mark.parametrize("name, change", [
    ("u-only", {"conditional": False}),
    ("h-only", {"unconditional": False}),
    ("fixed", {"sequential": False}),
    ("random-cases", {"coverage": False}),
    ("score-only", {"resolved": False}),
    ("single", {"agents": "single"}),
    ("population-1", {"population": 1}),
])
def test_switches_of_the_ablations(root, name, change):
    seen = []
    settings = dict(PCE_SETTINGS, designer="llm", rounds=2, **change)
    run = make_run(root / "x", name, settings, client=spying_client(seen, name), calls=20)
    result = pce.run(run)
    assert result["rounds"] == 2
    edits = [edit for record in records(run).values() for edit in record["edits"] if edit["outcome"] != "not compiled"]
    children = [edit[kind] for edit in edits for kind in ("unconditional", "conditional") if kind in edit]
    assert edits and children
    roles = [role for role, _ in seen]
    design = next(packet for role, packet in seen if role == "design")
    system = json.loads((run.directory / "calls" / "r001-design" / "request.json").read_text())["messages"][0]["content"]
    if name == "u-only":
        assert all("conditional" not in e and "condition" not in e for e in edits)
        assert "Condition. Every edit also has" not in system
    else:
        assert any("conditional" in e for e in edits)
    if name == "h-only":
        assert all("unconditional" not in e for e in edits)
    if name == "fixed":
        assert all("p_value" not in child for child in children)
        assert all(child["cases"] == 8 for child in children if child["stage"] != "condition never positive"
                   and "switching_cases_share" not in child)
        assert all(child.get("validation_cases", 4) == 4 for child in children)
    if name == "random-cases":
        assert all(child["cases"] in (4, 8) for child in children if "cases" in child)
    if name == "score-only":
        assert set(design["evidence"]) == {"mean_tardiness_minutes"}
        assert all("switching_cases_share" not in child for item in design["history"]
                   for child in (item.get("conditional", {}),))
    else:
        assert "state_features" in design["evidence"]
    if name == "single":
        assert "diagnosis" not in roles and "hypothesis" not in design
    else:
        assert "diagnosis" in roles
    if name == "population-1":
        assert all(len(record["population"]) == 1 for record in records(run).values())
        assert all(slot["operator"] != "crossover" for record in records(run).values() for slot in record["slots"])
