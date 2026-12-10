"""Benchmark design, calibrated values and registered case panels."""

from functools import lru_cache
from itertools import product

from rhca.config import CONFIGS, raw
from rhca.util import read_json, seed_for

NAMESPACE = "rhca-v2"
PANELS = ("development", "validation", "tuning", "pilot", "generalisation")


def design():
    """The hand-written benchmark design (configs/benchmark.yaml)."""
    return raw("benchmark.yaml")


@lru_cache(maxsize=1)
def calibrated():
    """Values chosen by the calibration (configs/calibration.json)."""
    path = CONFIGS / "calibration.json"
    if not path.exists():
        raise FileNotFoundError("configs/calibration.json is missing: run `python -m rhca.cli calibrate`")
    return read_json(path)["chosen"]


def structures():
    """Size, scenario and relocation multiplier of the main configurations."""
    d = design()
    return list(product(d["sizes"], d["scenarios"], d["relocation"]))


def configurations(loads=None, scenarios=None):
    """The main configurations: size, scenario, load level, relocation multiplier."""
    d = design()
    loads = calibrated()["loads"] if loads is None else loads
    return list(product(d["sizes"], scenarios or d["scenarios"], loads, d["relocation"]))


def case_spec(panel, size, scenario, load, relocation, index, *, due_factor, orders=None,
              namespace=NAMESPACE, tag=""):
    """A case specification. The seed depends only on the namespace and the case name.

    The confirmatory panel passes the protocol-lock hash as namespace, so its
    cases cannot be generated before the lock exists. ``tag`` extends the name
    without changing the seed (the calibration uses it to compare due-date
    factors on the same arrivals).
    """
    d = design()
    shape = d["sizes"][size]
    name = (
        f"{panel}-{size}-{scenario}-{round(100 * load):03d}-{round(100 * relocation):03d}-{index:02d}"
    )
    return dict(
        instance_id=name + tag,
        seed=seed_for(f"{namespace}/{name}"),
        parameters=dict(
            scale=size,
            scenario=scenario,
            load_ratio=float(load),
            relocation_multiplier=float(relocation),
            due_tightness="medium",
            worker_skill_density=d["skills"]["worker"],
            robot_capability_density=d["skills"]["robot"],
            instance_parameters=dict(
                S=shape["stages"],
                M=shape["cells"],
                H=shape["workers"],
                R=shape["robots"],
                J=int(orders or shape["orders"]),
                V=shape["products"],
            ),
            load_definition=d["load_definition"],
            due_basis=d["due_basis"],
            due_factor=[float(due_factor[0]), float(due_factor[1])],
        ),
    )


def panel(name, *, lock_hash=None):
    """The cases of a panel, in a fixed order."""
    d, chosen = design(), calibrated()
    settings = d["panels"][name]
    due = chosen["due_factor"]
    if name == "generalisation":
        shift = settings["tight_due_factor_shift"]
        tight = [due[0] + shift, due[1] + shift]
        unseen = [
            case_spec("unseen", *config, 0, due_factor=due)
            for config in configurations(scenarios=settings["scenarios"])
        ]
        tighter = [case_spec("tight", *config, 0, due_factor=tight) for config in configurations()]
        return unseen + tighter
    if name == "confirmatory":
        if not lock_hash:
            raise ValueError("the confirmatory panel exists only after the protocol lock")
        namespace = lock_hash
    elif name in PANELS:
        namespace = NAMESPACE
    else:
        raise ValueError(f"unknown panel {name!r}")
    cases = []
    for config in configurations():
        orders = chosen["short_orders"][config[0]] if settings.get("short") else None
        for index in range(settings["cases"]):
            cases.append(
                case_spec(name, *config, index, due_factor=due, orders=orders, namespace=namespace)
            )
    return cases


def configuration_of(spec):
    """(size, scenario, load, relocation) of a case specification."""
    p = spec["parameters"]
    return p["scale"], p["scenario"], p["load_ratio"], p["relocation_multiplier"]
