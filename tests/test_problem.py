"""Instance generator: load definitions, due-date bases and determinism."""

from dataclasses import asdict

import numpy as np
import pytest

from rhca.episode import instance
from rhca.problem.generator import InstanceGenerator
from tests.conftest import make_spec


def _bottleneck_utilisation(case):
    """Realised utilisation of the busiest stage at unit efficiency."""
    stages = case.num_stages
    cells = np.bincount(np.asarray(case.cell_stage), minlength=stages)
    work = np.zeros(stages)
    for order in case.orders:
        for s in case.product_routes[order.product_type]:
            work[s] += case.base_process_time[order.product_type][s]
    span = max(o.release_time for o in case.orders) - min(o.release_time for o in case.orders)
    return float(np.max(work / cells) / span)


@pytest.mark.parametrize("scenario", ["D1", "D2", "D3", "D4", "D5"])
@pytest.mark.parametrize("load", [0.7, 0.9])
def test_bottleneck_definition_hits_the_requested_utilisation(scenario, load):
    # Many orders make the realised arrival process close to its expectation.
    values = [
        _bottleneck_utilisation(
            instance(make_spec("S", scenario, load, seed=seed, orders=3000))[0]
        )
        for seed in range(3)
    ]
    assert np.mean(values) == pytest.approx(load, rel=0.05)


def test_work_content_definition_overloads_the_bottleneck():
    spec = make_spec("M", "D1", 0.65, seed=3, orders=3000, load_definition="work_content",
                     due_basis="minimum", due_factor=None)
    assert _bottleneck_utilisation(instance(spec)[0]) > 1.0


def test_nominal_due_dates_use_base_processing_times():
    case, _ = instance(make_spec("S", "D1", 0.8, seed=5, due_factor=(1.5, 2.5)))
    for order in case.orders:
        nominal = sum(
            case.base_process_time[order.product_type][s]
            for s in case.product_routes[order.product_type]
        )
        factor = (order.due_date - order.release_time) / nominal
        assert 1.5 - 1e-9 <= factor <= 2.5 + 1e-9
    assert case.generation_meta["due_date"] == {"basis": "nominal", "factor_range": [1.5, 2.5]}


def test_generation_is_deterministic_and_seed_dependent():
    generator = InstanceGenerator()
    a, b, c = (
        generator.sample(**make_spec(seed=s)["parameters"], seed=s, instance_id="x")
        for s in (7, 7, 8)
    )
    assert asdict(a) == asdict(b)
    assert asdict(a) != asdict(c)


def test_objective_uses_unit_weights():
    case, _ = instance(make_spec("S", "D5", 0.8, seed=2))
    assert {o.weight for o in case.orders} == {1}


def test_unknown_options_are_rejected():
    generator = InstanceGenerator()
    with pytest.raises(ValueError):
        generator.sample(scale="S", scenario="D1", seed=1, load_definition="other")
    with pytest.raises(ValueError):
        generator.sample(scale="S", scenario="D1", seed=1, due_basis="other")
    with pytest.raises(ValueError):
        generator.sample(scale="S", scenario="D1", seed=1, due_factor=[2.0, 1.0])
