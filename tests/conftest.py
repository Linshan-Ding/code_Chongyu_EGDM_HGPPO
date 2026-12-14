"""Shared fixtures: recorded v1 reference results and small instance specifications."""

import json
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"S": (4, 7, 5, 4, 35, 3), "M": (6, 12, 8, 7, 80, 5), "L": (8, 18, 12, 10, 160, 8)}


@pytest.fixture(autouse=True)
def no_paid_model_calls(monkeypatch):
    """Unit tests cannot inherit the real cluster queue or a signed-in Codex CLI."""
    monkeypatch.delenv("RHCA_CODEX_QUEUE", raising=False)
    monkeypatch.setenv("RHCA_CODEX_EXECUTABLE", str(ROOT / "tests" / "codex-disabled-during-tests"))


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


# -- small design runs for the search layer ---------------------------------

PCE_SETTINGS = dict(
    edits=3, population=6, conditional=True, unconditional=True, sequential=True, coverage=True,
    resolved=True, agents="dual", designer="random",
    screening=dict(cases=4, keep=3), refinement=dict(cases=4, keep=2), promotion_alpha=0.2,
    fixed=dict(short_cases=8, finalists=2, validation_blocks=1),
    simplify_every=2, history_rounds=4, rounds=3,
    caps=dict(diagnosis=4096, design=4096, repair=4096),
)


def tiny_cases(panel, orders, replicates=1):
    """Twelve small S-size configurations (three scenarios, two loads, two relocation levels)."""
    from itertools import product

    from rhca.study.benchmark import case_spec

    return [
        case_spec(panel, "S", scenario, load, relocation, index, due_factor=[1.5, 1.9],
                  orders=orders, namespace="rhca-tests")
        for scenario, load, relocation, index in product(
            ("D1", "D3", "D4"), (0.9, 1.2), (0.5, 2.0), range(replicates))
    ]


def tiny_panels():
    return {"development": tiny_cases("development", 8, 2), "validation": tiny_cases("validation", 10)}


def make_run(root, name, algorithm_settings, *, seed=3, client=None, calls=0, tokens=10**6,
             orders=60000, cases=None):
    """A design-run context on the small cases, with the episode cache under ``root``."""
    from rhca.search.common import Run
    from rhca.search.evaluation import Evaluator

    budget = dict(calls=calls if client is not None else 0,
                  output_tokens=tokens if client is not None else 0, simulated_orders=orders)
    evaluator = Evaluator(root / "episodes", orders)
    return Run(root / "design" / name, name, algorithm_settings, seed, budget, client, evaluator,
               cases or tiny_panels())
