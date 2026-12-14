"""Descriptive checks of generalisation, speed, and heterogeneity. No new tests."""

from statistics import fmean

import numpy as np

from pce2.analysis import write_csv
from pce2.panels import CONTROLS, ENDPOINTS, METHOD, REPS, mask
from pce2.study import OFF, STATIC, collect, require
from rhca.util import read_json


def subgroups(groups, cases):
    """Use a single comparator per subset, never a per-case oracle."""
    subsets = {}
    for endpoint in (*ENDPOINTS, "unseen", "tight"):
        cols = mask(cases, endpoint)
        subsets[endpoint] = cols
        for field in ("load", "size", "scenario", "relocation", "part"):
            values = sorted({cases[i][field] for i in cols})
            if len(values) == 1:
                continue
            for value in values:
                subsets[f"{endpoint}/{field}/{value}"] = [
                    i for i in cols if cases[i][field] == value
                ]
    matrices = {m: np.asarray([r["z"] for r in rr]) for m, rr in groups.items()}
    records = []
    for name, cols in subsets.items():
        scores = {m: float(a[:, cols].mean()) for m, a in matrices.items()}
        best = min(CONTROLS, key=scores.get)
        x = matrices[METHOD][:, cols]
        y = matrices[best][:, cols]
        d = x.mean(axis=0) - y.mean(axis=0)
        records.append(
            {
                "subset": name,
                "cases": len(cols),
                "best_control": best,
                "control_mean": scores[best],
                "difference": scores[METHOD] - scores[best],
                "reduction": 1 - scores[METHOD] / scores[best]
                if scores[best]
                else None,
                "better": int((d < -1e-9).sum()),
                "equal": int((abs(d) <= 1e-9).sum()),
                "worse": int((d > 1e-9).sum()),
                "designs_better": int((x.mean(axis=1) < scores[best]).sum()),
                "r2_case_p90": float(np.quantile(x.mean(axis=0), 0.9)),
                "control_case_p90": float(np.quantile(y.mean(axis=0), 0.9)),
                **scores,
            }
        )
    return records


def method_measures(groups, cases):
    rows = []
    for key in ENDPOINTS:
        cols = mask(cases, key)
        for method, group in groups.items():

            def average(column, group=group, cols=cols):
                return fmean(row[column][i] for row in group for i in cols)

            row = {
                "endpoint": key,
                "method": method,
                "cases": len(cols),
                "runs": len(group),
                "tardiness": average("z"),
                "fraction_tardy": average("tardy"),
                "ms_per_event": fmean(
                    r["decision_ms"][i] / r["events"][i] for r in group for i in cols
                ),
                "mean_of_case_p95_ms": average("p95_ms"),
            }
            for column in ("moves", "replacements", "deferred", "pressure_events"):
                row[column] = (
                    average(column) if method in (METHOD, OFF, STATIC) else None
                )
            rows.append(row)
    return rows


def usage(home, phase):
    results = [
        read_json(home / phase / f"run-{i:02d}" / "result.json")
        for i in range(REPS[phase])
    ]
    charges = [c for r in results for c in r["charges"]]
    return {
        "phase": phase,
        "designs": len(results),
        "calls": len(charges),
        **{
            k: sum(c[k] for c in charges)
            for k in (
                "attempts",
                "prompt_tokens",
                "cached_prompt_tokens",
                "output_tokens_charged",
                "unknown_output_tokens",
            )
        },
        "model_candidates": sum(r["model_candidates"] for r in results),
        "simulated_orders": sum(r["usage"]["simulated_orders"] for r in results),
        "unique_solvers": len({r["solver"] for r in results}),
    }


def regressions(groups, cases, results):
    """Keep the registered endpoint comparator fixed across cases, including losses."""
    losses = []
    for key in ENDPOINTS:
        best = results[key]["best"]
        by_case = []
        for col in mask(cases, key):
            score = {
                m: fmean(r["z"][col] for r in groups[m])
                for m in (METHOD, best, OFF, STATIC)
            }
            diff = score[METHOD] - score[best]
            if diff <= 1e-9:
                continue
            by_case.append(
                {
                    "endpoint": key,
                    **cases[col],
                    "best_control": best,
                    "control_tardiness": score[best],
                    "r2_tardiness": score[METHOD],
                    "excess_minutes": diff,
                    "without_replacement": score[OFF],
                    "fixed_forecast": score[STATIC],
                    "mean_replacements": fmean(
                        r["replacements"][col] for r in groups[METHOD]
                    ),
                }
            )
        require(
            len(by_case) == results[key]["comparisons"][best]["cases_worse"],
            "Loss count",
        )
        losses.extend(sorted(by_case, key=lambda row: -row["excess_minutes"]))
    return losses


def describe(home, phase):
    data, proof = collect(home, phase)
    cases = proof["cases"]
    subsets = subgroups(data[phase], cases)
    meta = method_measures(data[phase], cases)
    locked = read_json(home / (phase + "-analysis.json"))["scores"]
    for s in subsets:
        if s["subset"] in locked:
            result = locked[s["subset"]]
            require(
                result["best"] == s["best_control"]
                and len(result["scores"]) == len(data[phase])
                and all(
                    abs(result["scores"][m]["mean"] - s[m]) < 1e-9 for m in data[phase]
                ),
                "Group summary mismatch",
            )
    write_csv(home / (phase + "-subgroups.csv"), subsets)
    write_csv(home / (phase + "-metrics.csv"), meta)
    losses = regressions(data[phase], cases, locked)
    if losses:
        write_csv(home / (phase + "-regressions.csv"), losses)
    return {r["subset"]: r for r in subsets}, meta
