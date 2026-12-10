"""Parameters of the rule baselines, tuned on the tuning panel.

Every rule of ``configs/study.yaml`` is run with every setting of its grid on
the cases of the tuning panel. The setting with the lowest mean tardiness is
kept for all later stages (ties: the first setting in grid order). The result
is stored in ``configs/tuned_rules.json`` and belongs to the locked material.
"""

from itertools import product

from rhca.config import CONFIGS, raw
from rhca.episode import run_episode
from rhca.study.benchmark import panel
from rhca.util import json_digest, process_pool, read_json, write_json

PATH = CONFIGS / "tuned_rules.json"


def grids(study=None):
    """Settings of every rule in grid order: {rule: [parameters, ...]}."""
    rules = (study or raw("study.yaml"))["rules"]
    return {
        name: [dict(zip(entry["grid"], values, strict=True)) for values in product(*entry["grid"].values())]
        for name, entry in rules.items()
    }


def descriptor(rule, parameters, seed=0):
    return {"rule": rule, "parameters": dict(parameters), "seed": int(seed)}


def _episode(job):
    root, spec, desc = job
    row = run_episode(root, spec, desc)
    return row["z"], row["tardy"]


def tune(root, workers=1, *, cases=None, study=None):
    """Run all grids on the tuning panel and return the record of the tuning."""
    cases = panel("tuning") if cases is None else cases
    table = grids(study)
    jobs = [(str(root), spec, descriptor(rule, parameters))
            for rule, settings in table.items() for parameters in settings for spec in cases]
    with process_pool(workers) as pool:
        rows = iter(list(pool.map(_episode, jobs, chunksize=4)))
    rules = {}
    for rule, settings in table.items():
        grid = []
        for parameters in settings:
            results = [next(rows) for _ in cases]
            grid.append({
                "parameters": parameters,
                "mean_tardiness": sum(r[0] for r in results) / len(cases),
                "tardy_share": sum(r[1] for r in results) / len(cases),
            })
        best = min(grid, key=lambda item: item["mean_tardiness"])
        rules[rule] = {"parameters": best["parameters"], "mean_tardiness": best["mean_tardiness"],
                       "grid": grid}
    return {
        "panel_sha256": json_digest(cases),
        "grid_sha256": json_digest(table),
        "cases": len(cases),
        "reference": min(rules, key=lambda rule: rules[rule]["mean_tardiness"]),
        "rules": rules,
    }


def save(record):
    write_json(PATH, record)


def tuned(study=None):
    """Tuned settings by rule and the name of the best rule (the reference rule).

    Raises ``ValueError`` when the stored tuning belongs to another tuning
    panel or to other grids.
    """
    if not PATH.exists():
        raise FileNotFoundError("configs/tuned_rules.json is missing: run `python -m rhca.cli tune`")
    record = read_json(PATH)
    if record["panel_sha256"] != json_digest(panel("tuning")) or record["grid_sha256"] != json_digest(grids(study)):
        raise ValueError("configs/tuned_rules.json belongs to another tuning panel or grid: "
                         "run `python -m rhca.cli tune`")
    return {rule: entry["parameters"] for rule, entry in record["rules"].items()}, record["reference"]


def solvers(study=None):
    """Descriptors of the tuned rules for an evaluation: {rule: [descriptor per seed]}."""
    study = study or raw("study.yaml")
    settings, _ = tuned(study)
    return {rule: [descriptor(rule, parameters, seed) for seed in range(study["rules"][rule].get("seeds", 1))]
            for rule, parameters in settings.items()}
