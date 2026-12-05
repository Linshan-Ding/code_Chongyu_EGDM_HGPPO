"""Calibrate rules and freeze one deployment per method on independent cases."""

from statistics import mean

from agent.paper.storage import json_digest, read_json

from .protocol import (
    EPS,
    GENERATIVE,
    METHODS,
    PCE_ARMS,
    PCE_PROFILE,
    PRIMARY,
    RULES,
    immutable,
)
from .simulation import descriptor_key, materialize, measure, prefix_equal


def deployed(desc, online_seeds):
    if desc.get("method") == "RH-ALNS":
        return [dict(desc, seed=s) for s in online_seeds]
    return [desc]


def per_option(root, pool, choices, cases, registry):
    expanded = {k: deployed(d, registry["online_seeds"]) for k, d in choices.items()}
    rows = measure(root, pool, [d for group in expanded.values() for d in group], cases)
    return {
        k: mean(mean(r["z"] for r in rows[descriptor_key(d)]) for d in ds)
        for k, ds in expanded.items()
    }


def tuning(root, reg, pool):
    target = root / "tuning" / "selected.json"
    if target.exists():
        return read_json(target)
    final = {}
    for method, grid in reg["grid"].items():
        opts = [
            dict(method=method, unit=True, parameters=params, seed=0) for params in grid
        ]
        choices = {descriptor_key(d): d for d in opts}
        scores = per_option(root, pool, choices, reg["panels"]["tuning"], reg)
        ranked = sorted(choices, key=lambda k: (scores[k], k))
        final[method] = {
            "scores": scores,
            "grid": choices,
            "shortlist": [choices[k] for k in ranked[:2]],
        }
    return immutable(target, final)


def choose(choices, scores):
    score = min(scores[k] for k in choices)
    tied = [k for k in choices if scores[k] <= score + EPS]
    return min(tied, key=lambda k: (len(str(choices[k].get("evolved", choices[k]))), k))


def freeze(root, reg, pool):
    from .evolution import archive_candidates

    target = root / "freeze.json"
    if target.exists():
        result = read_json(target)
        if result["registry"] != json_digest(reg):
            raise ValueError("Freeze and registration differ")
        return result
    supplement = reg["profile"] == PCE_PROFILE
    catalog, by_run, by_method = {}, {}, {}
    for method in PCE_ARMS if supplement else GENERATIVE:
        for seed in reg["seeds"]:
            path = (
                root
                / "variants"
                / method
                / f"seed-{seed}"
                / f"r{reg['rounds']:02}"
                / "round.json"
            )
            if not path.exists() or read_json(path)["status"] != "complete":
                raise RuntimeError(f"Incomplete formal training: {method}/{seed}")
            opts = archive_candidates(root, method, seed, reg["rounds"])
            if not opts:
                raise ValueError("Empty eligible archive")
            by_run[f"{method}/{seed}"] = list(opts)
            catalog.update(opts)
        by_method[method] = sorted(
            {k for s in reg["seeds"] for k in by_run[f"{method}/{s}"]}
        )
    if not supplement:
        graph = read_json(root / "graph" / "complete.json")
        tuned = read_json(root / "tuning" / "selected.json")
        for seed in reg["seeds"]:
            desc = graph[str(seed)]["model"]
            k = descriptor_key(desc)
            catalog[k] = desc
            by_run[f"Graph-Residual/{seed}"] = [k]
        by_method["Graph-Residual"] = [
            k for s in reg["seeds"] for k in by_run[f"Graph-Residual/{s}"]
        ]
        for method in RULES:
            opts = {descriptor_key(d): d for d in tuned[method]["shortlist"]}
            by_method[method] = list(opts)
            catalog.update(opts)
    selected = reg["panels"]["selection"]
    materialize(root, selected)
    scores = per_option(root, pool, catalog, selected, reg)

    def best(keys):
        return choose({k: catalog[k] for k in keys}, scores)

    result = dict(
        registry=json_digest(reg),
        selection=json_digest(selected),
        scores=scores,
        catalog=catalog,
        primary=PCE_ARMS[0] if supplement else PRIMARY,
        methods={m: best(by_method[m]) for m in (PCE_ARMS if supplement else METHODS)},
        runs={n: best(keys) for n, keys in by_run.items()},
        eligible=by_run,
    )
    for key in set(result["methods"].values()) | set(result["runs"].values()):
        # The run's mapping authenticates the policy and every checkpoint before unveiling.
        if descriptor_key(catalog[key]) != key:
            raise ValueError("Solver identity mismatch")
        prefix_equal(root, catalog[key], selected[0])
    return immutable(target, result)


def deployment_catalog(reg, freeze):
    return {
        method: deployed(freeze["catalog"][k], reg["online_seeds"])
        for method, k in freeze["methods"].items()
    }
