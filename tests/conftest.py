"""Shared fixtures: recorded v1 reference results and small instance specifications."""

import json
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"S": (4, 7, 5, 4, 35, 3), "M": (6, 12, 8, 7, 80, 5), "L": (8, 18, 12, 10, 160, 8)}


@lru_cache(maxsize=1)
def _golden():
    return json.loads((ROOT / "tests/golden/v1_golden.json").read_text(encoding="utf8"))


@pytest.fixture(scope="session")
def golden():
    return _golden()


def v1_spec(index):
    """Specification of a recorded first-study case (overloaded, deep backlog)."""
    return _golden()["instances"][index]["spec"]


def v2_descriptor(old):
    """Translate a v1 solver descriptor into the v2 format."""
    if "evolved" in old:
        return {"program": old["evolved"]}
    return {"rule": old["method"], "parameters": old["parameters"], "seed": old["seed"]}


def make_spec(
    size="S",
    scenario="D1",
    load=0.8,
    relocation=0.5,
    seed=1,
    *,
    orders=None,
    load_definition="bottleneck",
    due_basis="nominal",
    due_factor=(1.5, 2.5),
    name=None,
):
    s, m, h, r, j, v = SIZES[size]
    parameters = dict(
        scale=size,
        scenario=scenario,
        load_ratio=load,
        relocation_multiplier=relocation,
        due_tightness="medium",
        worker_skill_density=0.75,
        robot_capability_density=0.65,
        instance_parameters=dict(S=s, M=m, H=h, R=r, J=orders or j, V=v),
        load_definition=load_definition,
        due_basis=due_basis,
    )
    if due_factor is not None:
        parameters["due_factor"] = list(due_factor)
    return dict(
        instance_id=name or f"test-{size}-{scenario}-{seed}",
        seed=seed,
        parameters=parameters,
    )
