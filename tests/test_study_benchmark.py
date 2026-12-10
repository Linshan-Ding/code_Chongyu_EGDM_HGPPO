"""Benchmark panels, their registry, the clairvoyant bounds and the tuned rules."""

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from rhca.config import CONFIGS, raw
from rhca.dsl.program import SEED
from rhca.episode import instance, simulate
from rhca.study import benchmark, exact, panels, tuning
from rhca.study.benchmark import REGISTERED, configuration_of, panel
from rhca.util import json_digest, read_json
from tests.conftest import tiny_cases

SIZES = {"development": 144, "validation": 36, "tuning": 36, "pilot": 72, "generalisation": 60, "tiny": 24}


def test_registered_panels_have_the_designed_sizes():
    assert set(REGISTERED) == set(SIZES)
    names = []
    for name, size in SIZES.items():
        cases = panel(name)
        assert len(cases) == size
        names += [spec["instance_id"] for spec in cases]
    assert len(names) == len(set(names))
    assert len({spec["seed"] for name in SIZES for spec in panel(name)}) == len(names)


def test_main_panels_are_balanced_over_the_configurations():
    chosen = benchmark.calibrated()
    for name, per_configuration in (("development", 4), ("validation", 1), ("tuning", 1), ("pilot", 2)):
        counts = Counter(configuration_of(spec) for spec in panel(name))
        assert len(counts) == 36 and set(counts.values()) == {per_configuration}
        assert {load for _, _, load, _ in counts} == set(chosen["loads"])
    orders = {spec["parameters"]["scale"]: spec["parameters"]["instance_parameters"]["J"]
              for spec in panel("development")}
    assert orders == chosen["short_orders"]
    full = {spec["parameters"]["scale"]: spec["parameters"]["instance_parameters"]["J"] for spec in panel("validation")}
    assert full == {"S": 35, "M": 80, "L": 160}
    assert all(spec["parameters"]["due_factor"] == chosen["due_factor"] for spec in panel("pilot"))


def test_generalisation_panel_has_unseen_scenarios_and_tighter_due_dates():
    cases = panel("generalisation")
    unseen = [spec for spec in cases if spec["instance_id"].startswith("unseen-")]
    tight = [spec for spec in cases if spec["instance_id"].startswith("tight-")]
    assert len(unseen) == 24 and len(tight) == 36
    assert {spec["parameters"]["scenario"] for spec in unseen} == {"D2", "D5"}
    low, high = benchmark.calibrated()["due_factor"]
    assert all(spec["parameters"]["due_factor"] == pytest.approx([low - 0.4, high - 0.4]) for spec in tight)


def test_confirmatory_cases_exist_only_with_a_lock_hash():
    with pytest.raises(ValueError, match="protocol lock"):
        panel("confirmatory")
    first, second = panel("confirmatory", lock_hash="a" * 64), panel("confirmatory", lock_hash="b" * 64)
    per_configuration = benchmark.design()["panels"]["confirmatory"]["cases"]
    assert len(first) == 36 * per_configuration and 2 <= per_configuration <= 4
    assert [spec["instance_id"] for spec in first] == [spec["instance_id"] for spec in second]
    assert all(a["seed"] != b["seed"] for a, b in zip(first, second))
    assert not {spec["seed"] for spec in first} & {spec["seed"] for name in SIZES for spec in panel(name)}
    with pytest.raises(ValueError, match="unknown panel"):
        panel("selection")


def test_calibration_record_belongs_to_the_present_design(monkeypatch):
    assert benchmark.calibration_is_current()
    changed = deepcopy(benchmark.design())
    changed["tiny"]["cases"] = 9          # not a calibrated part
    monkeypatch.setattr(benchmark, "design", lambda: changed)
    assert benchmark.calibration_is_current()
    changed["calibration"]["targets"]["level_tardy_share"] = [0.2, 0.6]
    assert not benchmark.calibration_is_current()


def test_registry_matches_regenerated_cases():
    registry = read_json(CONFIGS / "panels.json")
    assert registry["design_sha256"] == benchmark.design_digest()
    assert registry["cases"] == SIZES
    for name in REGISTERED:
        stored = registry["panels"][name]
        cases = panel(name)
        assert [entry["instance_id"] for entry in stored] == [spec["instance_id"] for spec in cases]
        for index in (0, len(cases) // 2, len(cases) - 1):
            case, fingerprint = instance(cases[index])
            assert stored[index] == {"instance_id": cases[index]["instance_id"], "seed": cases[index]["seed"],
                                     "orders": len(case.orders), "spec_sha256": json_digest(cases[index]),
                                     "data_sha256": fingerprint}


@pytest.mark.slow
def test_full_registry_check():
    assert panels.check(workers=2)["cases"] == SIZES


def test_registry_check_reports_a_changed_case(monkeypatch):
    stored = read_json(CONFIGS / "panels.json")
    monkeypatch.setattr(panels, "REGISTERED", ("tiny",))
    changed = deepcopy(stored)
    changed["panels"]["tiny"][3]["data_sha256"] = "0" * 64
    monkeypatch.setattr(panels, "read_json", lambda path: changed)
    with pytest.raises(ValueError, match="panel tiny: 1 cases differ"):
        panels.check()


# -- clairvoyant bounds -------------------------------------------------------

def test_closure_gives_shortest_relocation_times():
    rng = np.random.default_rng(0)
    matrix = rng.uniform(1.0, 9.0, size=(2, 5, 5))
    for resource in matrix:
        np.fill_diagonal(resource, 0.0)
    closed = np.array(exact.closure(matrix.tolist()))
    assert (closed <= matrix + 1e-12).all() and (closed < matrix - 1e-9).any()
    for resource in closed:
        via = resource[:, :, None] + resource[None, :, :]          # i -> k -> j at [i, k, j]
        assert (resource[:, None, :] <= via + 1e-9).all()
    assert np.allclose(exact.closure(closed.tolist()), closed)


def test_stored_bounds_belong_to_the_tiny_panel():
    bounds = exact.bounds()
    cases = panel("tiny")
    assert set(bounds) == {spec["instance_id"] for spec in cases}
    for spec in cases:
        row = bounds[spec["instance_id"]]
        assert row["data_sha256"] == instance(spec)[1] and row["orders"] == 6
        assert row["lower_bound"] >= 0.0
        if row["proven_optimal"]:
            assert row["incumbent"] == pytest.approx(row["lower_bound"], abs=1e-6)
        elif row["incumbent"] is not None:
            assert row["incumbent"] >= row["lower_bound"] - 1e-6


def test_no_simulated_schedule_beats_a_clairvoyant_bound():
    bounds = exact.bounds()
    solvers = ({"program": dict(SEED)},
               {"rule": "Urgent-ATC", "parameters": {"atc_k": 4.0}, "seed": 0},
               {"rule": "Fixed-ATC", "parameters": {"atc_k": 2.0}, "seed": 0})
    for spec in panel("tiny"):
        for desc in solvers:
            assert simulate(spec, desc)[0]["z"] >= bounds[spec["instance_id"]]["lower_bound"] - 1e-6


def test_bound_of_a_fast_case_is_reproduced():
    stored = exact.bounds()
    fast = min((row for row in stored.values() if row["proven_optimal"]), key=lambda row: row["seconds"])
    spec = next(spec for spec in panel("tiny") if spec["instance_id"] == fast["instance_id"])
    row = exact.lower_bound((spec, 120.0))
    assert row["proven_optimal"] and row["lower_bound"] == pytest.approx(fast["lower_bound"], abs=1e-6)
    assert row["data_sha256"] == fast["data_sha256"] and row["operations"] == fast["operations"]


# -- tuned rules --------------------------------------------------------------

def test_tuned_rules_are_the_best_settings_of_their_grids():
    settings, reference = tuning.tuned()
    record = read_json(tuning.PATH)
    grids = tuning.grids()
    assert set(settings) == set(grids) == set(raw("study.yaml")["rules"])
    assert record["cases"] == 36 and record["panel_sha256"] == json_digest(panel("tuning"))
    for rule, entry in record["rules"].items():
        assert [item["parameters"] for item in entry["grid"]] == grids[rule]
        best = min(entry["grid"], key=lambda item: item["mean_tardiness"])
        assert entry["parameters"] == best["parameters"] == settings[rule]
        assert entry["mean_tardiness"] == best["mean_tardiness"]
    assert reference == min(record["rules"], key=lambda rule: record["rules"][rule]["mean_tardiness"])
    solvers = tuning.solvers()
    assert [desc["seed"] for desc in solvers["RH-ALNS"]] == [0, 1, 2]
    assert all(len(solvers[rule]) == 1 for rule in solvers if rule != "RH-ALNS")
    assert solvers[reference][0] == {"rule": reference, "parameters": settings[reference], "seed": 0}


def test_tuning_picks_the_setting_with_the_lowest_mean(tmp_path):
    study = {"rules": {"Urgent-ATC": {"grid": {"atc_k": [0.5, 4.0]}},
                       "Fixed-ATC": {"grid": {"atc_k": [2.0]}}}}
    cases = tiny_cases("tuning", 10)[:6]
    record = tuning.tune(tmp_path, cases=cases, study=study)
    urgent = record["rules"]["Urgent-ATC"]
    values = []
    for parameters in ({"atc_k": 0.5}, {"atc_k": 4.0}):
        rows = [simulate(spec, tuning.descriptor("Urgent-ATC", parameters))[0]["z"] for spec in cases]
        values.append(sum(rows) / len(rows))
    assert [item["mean_tardiness"] for item in urgent["grid"]] == pytest.approx(values)
    assert urgent["parameters"] == {"atc_k": [0.5, 4.0][int(np.argmin(values))]}
    assert record["reference"] in ("Urgent-ATC", "Fixed-ATC") and record["cases"] == 6
    assert tuning.tune(tmp_path, cases=cases, study=study) == record     # from the cache
