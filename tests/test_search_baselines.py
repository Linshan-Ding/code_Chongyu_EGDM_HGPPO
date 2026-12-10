"""Comparison methods: EoH, ReEvo, EvoDR, independent sampling and GPHH."""

import json
import random

import pytest

from rhca.dsl.canonical import canonical
from rhca.dsl.program import SEED
from rhca.llm import StubClient
from rhca.search import eoh, evodr, gphh, reevo, sampling
from rhca.search.space import random_program
from rhca.search.stubs import client as stub_client
from rhca.search.stubs import responders
from rhca.search.whole import Individual
from tests.conftest import make_run

SETTINGS = {
    "eoh": dict(population=2, parents=2, fitness_blocks=2, caps=dict(program=4096)),
    "reevo": dict(population=2, initial_population=3, mutation_rate=0.5, fitness_blocks=2,
                  caps=dict(program=4096, reflection=2048)),
    "evodr": dict(population=3, tournament=2, fitness_blocks=2, caps=dict(program=4096, analysis=2048)),
    "sampling": dict(batch=4, fitness_blocks=2, caps=dict(program=4096)),
}
MODULES = {"eoh": eoh, "reevo": reevo, "evodr": evodr, "sampling": sampling}
GPHH = dict(population=8, elites=2, tournament=3, crossover=0.8, mutation=0.15, initial_depth=[1, 4],
            mutation_depth=3,
            crossover_types=dict(dispatch=0.3, layout=0.3, gate=0.1, condition=0.1, parameters=0.1, structure=0.1),
            mutation_types=dict(expression=0.5, parameters=0.2, split=0.2, collapse=0.1),
            batch=4, finalists=3, fitness_blocks=2, generations=4)


def records(run):
    return {path.name: json.loads(path.read_text()) for path in sorted((run.directory / "records").glob("*.json"))}


def individual(fitness, name="p"):
    return Individual(name, dict(SEED), "", fitness, "test")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return tmp_path_factory.mktemp("baselines")


@pytest.mark.parametrize("name", list(SETTINGS))
def test_language_model_baseline_runs_within_its_budget(root, name):
    run = make_run(root, name, SETTINGS[name], client=stub_client(), calls=16, tokens=40000)
    result = MODULES[name].run(run)
    assert result["status"] == "complete" and result["stopped"] == "language-model budget exhausted"
    assert result["calls"] <= 16 and result["tokens"]["output_tokens_charged"] <= 40000
    assert result["ledger"]["simulated_orders"] <= 60000
    assert canonical(result["program"]) == result["program"]
    assert result["fitness_cases"] == 8
    # The public starting program is evaluated first, so the output is never worse than it.
    start = result["trajectory"][0]
    assert start["calls"] == 0 and start["simulated_orders"] == 80
    seed = run.evaluator.key(SEED)
    fitness_cases = [spec for spec in run.cases["validation"] if run.evaluator.known(seed, spec)]
    assert len(fitness_cases) == 8
    assert result["fitness"] <= run.evaluator.mean(seed, fitness_cases) + 1e-9
    assert result["programs_evaluated"] >= 2
    # A second execution reads the sealed answers and the cached episodes.
    again = MODULES[name].run(make_run(root, name, SETTINGS[name], client=stub_client(), calls=16, tokens=40000))
    assert again == result


def test_unusable_answers_are_returned_once_for_repair(root):
    table = responders()
    asked = []

    def stubborn(packet, rng):
        asked.append("error" in packet)
        if "error" not in packet:
            return {"description": "no program"}
        return table["sampling"](packet, rng)

    run = make_run(root, "repair", SETTINGS["sampling"], client=StubClient({"sampling": stubborn}, label="repair"),
                   calls=8)
    result = sampling.run(run)
    assert asked == [False] * 4 + [True] * 4 and result["calls"] == 8
    assert result["answers_rejected"] == 0 and result["programs_evaluated"] == 5
    request = json.loads((run.directory / "calls" / "b001-00-repair" / "request.json").read_text())
    packet = json.loads(request["messages"][1]["content"])
    assert packet["error"] == 'the reply has no "program" field' and packet["previous_reply"] == {"description": "no program"}

    hopeless = make_run(root, "hopeless", SETTINGS["sampling"],
                        client=StubClient({"sampling": lambda packet, rng: {"program": {"dispatch": 1}}}, label="bad"),
                        calls=8)
    result = sampling.run(hopeless)
    assert result["answers_rejected"] == 4 and result["programs_evaluated"] == 1
    assert result["program"] == canonical(SEED)


def test_token_budget_limits_the_requests(root):
    run = make_run(root, "tokens", SETTINGS["sampling"], client=stub_client(), calls=100, tokens=5000)
    result = sampling.run(run)
    assert result["tokens"]["output_tokens_charged"] <= 5000
    assert result["stopped"] == "language-model budget exhausted" and result["calls"] < 100


def test_eoh_population_management_and_selection():
    population = [individual(3.0, "a"), individual(1.0, "b"), individual(1.0, "c"), individual(2.0, "d")]
    assert [x.pid for x in eoh.manage(population, 2)] == ["b", "d"]
    rng = random.Random(1)
    draws = [eoh.select(population, 1, rng)[0].pid for _ in range(4000)]
    # Probability proportional to 1 / (rank + N): 1/5, 1/6, 1/7, 1/8 for ranks 1..4.
    share = draws.count("b") / len(draws)
    weights = [1 / 5, 1 / 6, 1 / 7, 1 / 8]
    assert share == pytest.approx(weights[0] / sum(weights), abs=0.03)


def test_reevo_selects_pairs_with_different_objective_values():
    rng = random.Random(2)
    population = [individual(3.0, "a"), individual(1.0, "b"), individual(1.0, "c")]
    pairs = reevo.select_pairs(population, 5, rng)
    assert len(pairs) == 5
    assert all(worse.fitness > better.fitness for worse, better in pairs)
    assert reevo.select_pairs([individual(1.0, "b"), individual(1.0, "c")], 2, rng) is None
    assert reevo.select_pairs(population[:1], 2, rng) is None


def test_evodr_tournament_and_elite_survival():
    rng = random.Random(3)
    population = [individual(float(i), str(i)) for i in range(6)]
    parents = evodr.tournament(population, 2, 2, rng)
    assert len(parents) == 2 and parents[0].pid != parents[1].pid
    winners = [evodr.tournament(population, 1, 6, rng)[0].pid for _ in range(5)]
    assert winners == ["0"] * 5
    survivors = evodr.survive(population + [individual(0.5, "new"), individual(0.0, "0")], 3)
    assert [x.pid for x in survivors] == ["0", "new", "1"]


def test_expression_trees_round_trip():
    for source in ("atc", "atc - 0.5 * slack", "min(z, flow) / (1 + moves)", "-(late - 0.2)",
                   "abs(z) + log1p(n) * -2.5", "max(backlog - 3.0, 0.25 - queue)"):
        tree = gphh.parse(source)
        assert gphh.parse(gphh.text(tree)) == tree
    tree = gphh.parse("atc - 0.5 * slack")
    paths = list(gphh.positions(tree))
    assert len(paths) == 5 and gphh.subtree(tree, (2, 1)) == 0.5
    assert gphh.text(gphh.graft(tree, (2,), "p")) == "(atc - p)"


def test_gp_operators_stay_inside_the_language():
    rng = random.Random(5)
    operators = gphh.Operators(GPHH, gphh.cuts_from(None))
    population = [operators.initial(rng, index) for index in range(12)]
    assert population[0] == canonical(SEED)
    assert len({json.dumps(p, sort_keys=True) for p in population}) > 8
    changed = 0
    for _ in range(150):
        a, b = rng.sample(population, 2)
        child = operators.crossover(rng, a, b) if rng.random() < 0.6 else operators.mutation(rng, a)
        assert canonical(child) == child
        changed += child != a
        population[rng.randrange(1, len(population))] = child
    assert changed > 120
    assert any("switch" in p for p in population)
    trees = [random_program(rng) for _ in range(5)]
    for tree in trees:
        assert canonical(operators.mutation(rng, tree)) is not None


def test_gphh_runs_and_resumes(root):
    run = make_run(root, "gphh", GPHH)
    result = gphh.run(run)
    assert result["status"] == "complete" and result["calls"] == 0
    assert result["generations"] == 4 and result["stopped"] == "generation limit reached"
    seed = run.evaluator.key(SEED)
    assert seed in result["finalists"] and result["fitness"] == min(v for v in result["finalists"].values() if v is not None)
    generations = records(run)
    assert list(generations) == [f"generation-{g:03d}.json" for g in range(5)]
    assert generations["generation-000.json"]["cases"] != generations["generation-001.json"]["cases"]
    assert gphh.run(make_run(root, "gphh", GPHH)) == result

    short = gphh.run(make_run(root, "gphh-short", dict(GPHH, generations=None), orders=1500))
    assert short["stopped"] == "simulation budget exhausted" and short["ledger"]["simulated_orders"] <= 1500
    # The final selection was affordable: the budget keeps a reserve for it.
    assert len(short["finalists"]) >= 2
