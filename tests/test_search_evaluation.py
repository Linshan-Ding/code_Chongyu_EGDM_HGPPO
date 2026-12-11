"""Evaluation service: ledger, exact derivation, paired statistics and balanced blocks."""

import itertools

import numpy as np
import pytest

import rhca.search.evaluation as evaluation
from rhca.dsl.edits import compile_twins
from rhca.dsl.program import SEED
from rhca.search.evaluation import Evaluator, OutOfBudget, balanced_blocks, orders_of, sign_flip_p
from tests.conftest import tiny_cases


def brute_force(differences):
    d = [x for x in differences if x != 0]
    total = sum(d)
    sums = [sum(s * x for s, x in zip(signs, d)) for signs in itertools.product((-1, 1), repeat=len(d))]
    return sum(s <= total + 1e-12 for s in sums) / len(sums)


def test_sign_flip_test_is_exact_for_small_samples():
    assert sign_flip_p([-1.0, -2.0, -3.0, -4.0]) == 1 / 16
    assert sign_flip_p([0.0, 0.0]) == 1.0
    assert sign_flip_p([]) == 1.0
    # Zero differences carry no information.
    assert sign_flip_p([-1.0, 0.0, -2.0, 0.0, -3.0]) == 1 / 8
    for sample in ([-3.0, 1.0, -2.0, -0.5, 0.25], [1.0, 2.0, -0.5], [-1.0, -1.0, 2.0, -3.0, -0.1, 0.4]):
        assert sign_flip_p(sample) == pytest.approx(brute_force(sample))
    assert sign_flip_p([2.0, 1.0, 3.0]) == 1.0


def test_sign_flip_test_samples_beyond_the_exact_range():
    rng = np.random.default_rng(1)
    better = list(-np.abs(rng.normal(1.0, 0.2, 24)))
    assert sign_flip_p(better, seed=5) == 1 / 20000
    noise = list(rng.normal(0.0, 1.0, 24))
    p = sign_flip_p(noise, seed=5)
    assert p == sign_flip_p(noise, seed=5)
    assert 0.02 < p < 0.98


def test_balanced_blocks_use_every_case_once_and_mix_configurations():
    cases = tiny_cases("development", 8, 2)
    blocks = balanced_blocks(cases, seed=11)
    ids = [spec["instance_id"] for block in blocks for spec in block]
    assert sorted(ids) == sorted(spec["instance_id"] for spec in cases)
    assert len(blocks) == 6 and all(len(block) == 4 for block in blocks)
    for block in blocks:
        groups = {(s["parameters"]["load_ratio"], s["parameters"]["relocation_multiplier"]) for s in block}
        assert len(groups) == 4
        assert len({s["parameters"]["scenario"] for s in block}) == 3
    assert balanced_blocks(cases, seed=11) == blocks
    assert balanced_blocks(cases, seed=12) != blocks


def test_ledger_charges_every_needed_episode_once(tmp_path):
    cases = tiny_cases("validation", 8)[:3]
    ev = Evaluator(tmp_path, 1000)
    seed = ev.key(SEED)
    ev.run([(seed, cases, ())])
    assert ev.spent == sum(orders_of(spec) for spec in cases) == 24
    assert ev.episodes == {"simulated": 3, "derived": 0}
    ev.run([(seed, cases, ())])
    assert ev.spent == 24
    # A second run on the same cache is charged the same amount.
    other = Evaluator(tmp_path, 1000)
    other.run([(other.key(SEED), cases, ())])
    assert other.spent == 24 and other.values(seed, cases) == ev.values(seed, cases)
    assert ev.mean(seed, cases) == pytest.approx(np.mean(ev.values(seed, cases)))
    assert ev.programs_evaluated() == 1


def test_worker_processes_return_the_same_rows(tmp_path):
    cases = tiny_cases("validation", 8)[:4]
    alone = Evaluator(tmp_path / "one", 1000)
    alone.run([(alone.key(SEED), cases, ())])
    pooled = Evaluator(tmp_path / "pool", 1000, workers=2)
    try:
        pooled.run([(pooled.key(SEED), cases, ())])
    finally:
        pooled.close()
    seed = alone.key(SEED)
    assert pooled.values(seed, cases) == alone.values(seed, cases)
    assert pooled.ledger() == alone.ledger()


def test_out_of_budget_has_no_side_effects(tmp_path):
    cases = tiny_cases("validation", 8)[:3]
    ev = Evaluator(tmp_path, 20)
    seed = ev.key(SEED)
    with pytest.raises(OutOfBudget):
        ev.run([(seed, cases, ())])
    assert ev.spent == 0 and ev.known(seed, cases[0]) is None
    assert not ev.affordable([(seed, cases, ())]) and ev.affordable([(seed, cases[:2], ())])
    ev.run([(seed, cases[:2], ())])
    assert ev.spent == 16
    assert ev.ledger() == {"simulated_orders": 16, "limit": 20, "simulated": 2, "derived": 0,
                           "derived_orders": 0}


def test_child_that_never_switches_is_derived_without_charge(tmp_path):
    cases = tiny_cases("validation", 8)[:2]
    ev = Evaluator(tmp_path, 1000)
    seed = ev.key(SEED)
    ev.run([(seed, cases, ())])
    edit = {"target": 0, "changes": {"dispatch": "wspt"}, "idea": "", "condition": [["backlog", "gt", 99.0]]}
    twins = compile_twins(ev.program(seed), edit)
    h, u = ev.key(twins.h), ev.key(twins.u)
    before = ev.spent
    ev.run([(h, cases, (seed, u))])
    assert ev.spent == before and ev.episodes["derived"] == 2
    assert ev.ledger()["derived_orders"] == 16
    assert ev.values(h, cases) == ev.values(seed, cases)
    assert ev.log(h, cases[0]) == ev.log(seed, cases[0])
    # The unconditional child differs and is simulated.
    ev.run([(u, cases, (seed,))])
    assert ev.spent == before + 16
    # A condition that always holds makes the child equal to its unconditional twin.
    always = compile_twins(ev.program(seed), {**edit, "condition": [["backlog", "gt", -1.0]]})
    a = ev.key(always.h)
    ev.run([(a, cases, (seed, u))])
    assert ev.spent == before + 16 and ev.values(a, cases) == ev.values(u, cases)


def test_failed_program_has_no_value(tmp_path, monkeypatch):
    cases = tiny_cases("validation", 8)[:2]
    real = evaluation.run_episode

    def failing(root, spec, desc, *, allow_invalid=False):
        if desc["program"]["dispatch"] == "wspt" and spec is not None and spec["instance_id"] == cases[1]["instance_id"]:
            return {"invalid": "ValueError: nonfinite program score"}
        return real(root, spec, desc, allow_invalid=allow_invalid)

    monkeypatch.setattr(evaluation, "run_episode", failing)
    ev = Evaluator(tmp_path, 1000)
    bad = ev.key({**SEED, "dispatch": "wspt"})
    ev.run([(bad, cases, ())])
    assert ev.z(bad, cases[0]) is not None and ev.z(bad, cases[1]) is None
    assert not ev.valid(bad, cases) and ev.mean(bad, cases) is None
    assert ev.spent == 16  # a failed episode is charged like any other
    with pytest.raises(KeyError):
        ev.log(bad, cases[1])
