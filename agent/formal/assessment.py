"""Independent selection, one prospective freeze, blind measurement and paired inference."""

import itertools
from statistics import mean, pstdev

from agent.paper.storage import json_digest, read_json

from .protocol import GENERATIVE, METHODS, PCE_ARMS, PCE_PROFILE, PRIMARY, immutable
from .selection import choose, deployed, deployment_catalog, per_option
from .selection import freeze as freeze
from .selection import tuning as tuning
from .simulation import descriptor_key, materialize, measure, replay
from .statistics import stats
from .tables import csv_file


def panel(root, reg, pool, split, *, verify=False):
    frozen = read_json(root / "freeze.json")
    if frozen["registry"] != json_digest(reg) or set(frozen["methods"]) != set(METHODS):
        raise ValueError("A complete, valid freeze is required")
    by_method = deployment_catalog(reg, frozen)
    run_list = {
        name: deployed(frozen["catalog"][k], reg["online_seeds"])
        for name, k in frozen["runs"].items()
    }
    all_desc = {
        descriptor_key(d): d
        for group in [*by_method.values(), *run_list.values()]
        for d in group
    }
    immutable(
        root / "test-opening.json",
        dict(
            freeze=json_digest(frozen),
            methods=frozen["methods"],
            solver_hashes=sorted(all_desc),
            panels={n: json_digest(reg["panels"][n]) for n in ("blind", "transfer")},
        ),
    )
    cases = reg["panels"][split]
    materialize(root, cases)
    if verify:
        it = map if pool is None else pool.map
        rows = {k: [] for k in all_desc}
        for r in it(replay, [(root, c, d) for d in all_desc.values() for c in cases]):
            rows[r["solver"]].append(r)
    else:
        rows = measure(root, pool, all_desc.values(), cases)
    rec = []
    for method, ds in by_method.items():
        for i, c in enumerate(cases):
            rs = [rows[descriptor_key(d)][i] for d in ds]
            if any(r["case"] != c["instance_id"] for r in rs):
                raise ValueError("Case order mismatch")
            rec.append(
                dict(
                    method=method,
                    case=c["instance_id"],
                    cell=c["cell"],
                    size=c["size"],
                    mean_tardiness=mean(r["z"] for r in rs),
                    online_runs=len(rs),
                    p95_ms=mean(r["p95_ms"] for r in rs),
                    decision_ms=mean(r["decision_ms"] for r in rs),
                )
            )
    if len(rec) != len(METHODS) * len(cases):
        raise ValueError("Missing case-method results")
    summary = stats(rec)
    per_size = {
        size: stats([r for r in rec if r["size"] == size])
        for size in sorted({r["size"] for r in rec})
    }
    seed_scores = {
        k: mean(mean(r["z"] for r in rows[descriptor_key(d)]) for d in ds)
        for k, ds in run_list.items()
    }
    variation = {
        m: dict(mean=mean(xs), standard_deviation=pstdev(xs), seeds=len(xs))
        for m in (*GENERATIVE, "Graph-Residual")
        if (xs := [seed_scores[f"{m}/{s}"] for s in reg["seeds"]])
    }
    result = dict(
        freeze=json_digest(frozen),
        case_count=len(cases),
        method_cases=len(rec),
        witness_count=len(all_desc) * len(cases),
        methods=summary,
        by_size=per_size,
        seed_scores=seed_scores,
        design_variation=variation,
        lead=all(
            next(r["mean_tardiness"] for r in summary if r["method"] == PRIMARY)
            < r["mean_tardiness"]
            for r in summary
            if r["method"] != PRIMARY
        ),
    )
    folder = root / "results" / split
    if verify:
        if read_json(folder / "summary.json") != result:
            raise ValueError("Independent replay changed results")
        immutable(
            folder / "verified.json",
            {"summary": json_digest(result), "witnesses": result["witness_count"]},
        )
    else:
        csv_file(folder / "per-case.csv", rec)
        csv_file(folder / "methods.csv", summary)
        for scope, t in per_size.items():
            csv_file(folder / (scope + ".csv"), t)
        immutable(folder / "summary.json", result)
    return result


def curves(root, reg, pool):
    from .evolution import archive_candidates

    frozen = read_json(root / "freeze.json")
    diag = reg["panels"]["diagnostic"]
    rows = []
    programs = {}
    methods = PCE_ARMS if reg["profile"] == PCE_PROFILE else GENERATIVE
    for method, seed in itertools.product(methods, reg["seeds"]):
        charged = 0
        for gen in range(reg["rounds"] + 1):
            archive = archive_candidates(root, method, seed, gen)
            if gen:
                log = read_json(
                    root
                    / "variants"
                    / method
                    / f"seed-{seed}"
                    / f"r{gen:02}"
                    / "round.json"
                )
                b = log["budget"]
                charged += b["candidate_episodes"] + b["promotion_episodes"]
            k = choose(archive, frozen["scores"])
            programs[k] = archive[k]
            rows.append(
                dict(
                    method=method,
                    seed=seed,
                    generation=gen,
                    charged_episodes=charged,
                    solver=k,
                )
            )
    scores = per_option(root, pool, programs, diag, reg)
    for row in rows:
        row["diagnostic_tardiness"] = scores[row["solver"]]
    csv_file(root / "results" / "search-curves.csv", rows)
    return rows
