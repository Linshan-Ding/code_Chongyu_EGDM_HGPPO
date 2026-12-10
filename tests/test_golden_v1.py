"""The restructured code reproduces recorded v1 results exactly.

The reference file was written by the v1 code at commit 1dde96e and checked
there against the published v1 tables (see archive/v1/tools/make_golden.py).
"""

from dataclasses import asdict, replace

import pytest

from rhca.episode import simulate
from rhca.problem.generator import InstanceGenerator
from rhca.util import json_digest
from tests.conftest import v2_descriptor

pytestmark = pytest.mark.golden


def _episodes(golden, *, rules, sizes):
    specs = {i["spec"]["instance_id"]: i["spec"] for i in golden["instances"]}
    for e in golden["episodes"]:
        old = golden["descriptors"][e["descriptor"]]
        if ("method" in old) == rules and e["case"].split("-")[3] in sizes:
            yield specs[e["case"]], v2_descriptor(old), e


def _check(golden, **selection):
    count = 0
    for spec, desc, expected in _episodes(golden, **selection):
        row = simulate(spec, desc)[0]
        got = (row["z"], row["events"], row["trace"], row["data_hash"])
        want = tuple(expected[k] for k in ("z", "events", "trace", "data_hash"))
        assert got == want, (desc, spec["instance_id"])
        count += 1
    return count


def test_v1_instances_are_regenerated_bit_for_bit(golden):
    generator = InstanceGenerator()
    assert len(golden["instances"]) == 88
    for item in golden["instances"]:
        spec = item["spec"]
        case = generator.sample(
            **spec["parameters"], seed=spec["seed"], instance_id=spec["instance_id"]
        )
        case = replace(case, orders=[replace(o, weight=1) for o in case.orders])
        assert json_digest(asdict(case)) == item["data_hash"], spec["instance_id"]


def test_rule_baselines_match_v1_on_small_cases(golden):
    assert _check(golden, rules=True, sizes="S") == 36


@pytest.mark.slow
def test_rule_baselines_match_v1_on_medium_and_large_cases(golden):
    assert _check(golden, rules=True, sizes="ML") == 32


def test_programs_match_v1_on_small_cases(golden):
    """The nine champion programs of the first study on six small cases."""
    assert _check(golden, rules=False, sizes="S") == 54


@pytest.mark.slow
def test_programs_match_v1_on_medium_and_large_cases(golden):
    assert _check(golden, rules=False, sizes="ML") == 39
