"""Analysis of a stage: outcomes, contrasts, usage and mechanism.

The analysis reads the evaluation of the test panels and the records of the
design runs and returns one JSON-serialisable dictionary; ``report.py``
renders it. Nothing here depends on the order in which runs were executed.

Failed episodes. A final program that fails on a test case has no result. Its
missing value is replaced by the worst result that any evaluated solver
obtained on that case, and the number of replaced values is reported for
every method.
"""

from collections import Counter

import numpy as np
from scipy import stats as scipy_stats

from rhca import search
from rhca.study import evaluation, exact, protocol, statistics, tuning
from rhca.util import read_json

COVERAGE_BINS = ((0.0, 0.0), (0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))
VALIDATION_STAGES = ("stopped in validation", "validated", "promoted")  # children compared on full-size cases


def matrices(record, order):
    """Results by solver name: ``{name: {"kind", "z", "tardy", "rows", "failed"}}``.

    ``z`` and ``tardy`` are arrays (rows x cases); the rows of a method are its
    design runs in index order, the rows of a rule its seeds (``rows`` holds
    the run indices or seeds). A reference program has one row.
    """
    table = record["solvers"]
    raw = {key: np.array([np.nan if v is None else v for v in entry["z"]], float)
           for key, entry in table.items()}
    stack = np.vstack(list(raw.values()))
    if np.isnan(stack).all(axis=0).any():
        raise ValueError("a test case has no valid result of any solver")
    worst = np.nanmax(stack, axis=0)
    rows = {}
    for run in sorted(record["runs"], key=lambda r: (order.index(r["method"]), r["index"])):
        entry = rows.setdefault(run["method"], ("method", [], []))
        entry[1].append(run["solver"])
        entry[2].append(run["index"])
    for rule in record["rules"]:
        entry = rows.setdefault(rule["rule"], ("rule", [], []))
        entry[1].append(rule["solver"])
        entry[2].append(rule["seed"])
    for reference in record["references"]:
        rows[reference["name"]] = ("reference", [reference["solver"]], [0])
    out = {}
    for name, (kind, keys, ids) in rows.items():
        z = np.vstack([np.where(np.isnan(raw[key]), worst, raw[key]) for key in keys])
        tardy = np.vstack([[np.nan if v is None else v for v in table[key]["tardy"]] for key in keys])
        out[name] = {"kind": kind, "z": z, "tardy": tardy, "rows": ids,
                     "failed": int(sum(len(table[key]["failed"]) for key in keys)),
                     "decision_ms_per_event": float(np.nanmean([
                         np.nan if d is None else d / e
                         for key in keys for d, e in zip(table[key]["decision_ms"], table[key]["events"])
                     ]))}
    return out


def _configuration(case):
    return f"{case['size']}-{case['scenario']}-{round(100 * case['load']):03d}-{round(100 * case['relocation']):03d}"


def panel_analysis(record, settings, order, labels, reference, *, main):
    """Summary, contrasts and configuration table of one test panel."""
    cases = record["cases"]
    strata = statistics.strata_of(cases)
    data = matrices(record, order)
    primary = settings["primary"]
    samples, seed = settings["bootstrap_samples"], settings["seed"]
    sizes = [case["size"] for case in cases]
    parts = [case["part"] for case in cases]
    reference_mean = float(data[reference]["z"].mean()) if reference in data else None
    summary = []
    for name, item in data.items():
        outcomes = item["z"].mean(axis=1)
        summary.append({
            "solver": name, "kind": item["kind"], "label": labels.get(name, name),
            **statistics.summary(item["z"]),
            "tardy_share": float(np.nanmean(item["tardy"])),
            "by_size": statistics.by_group(item["z"], sizes),
            "by_part": statistics.by_group(item["z"], parts) if len(set(parts)) > 1 else {},
            "runs_better_than_reference": None if reference_mean is None
            else int(np.count_nonzero(outcomes < reference_mean)),
            "failed_episodes": item["failed"],
            "decision_ms_per_event": item["decision_ms_per_event"],
            "outcomes": [[row, float(value)] for row, value in zip(item["rows"], outcomes)],
        })
    contrasts = []
    if primary in data:
        first = data[primary]["z"]
        members = {name: data[name]["z"] for name in settings["family"] if name in data} if main else {}
        for row in statistics.family(first, members, strata, samples=samples, seed=seed):
            contrasts.append({"family": "primary", "label": labels.get(row["method"], row["method"]), **row})
        others = [name for name in data if name != primary and name not in members]
        for number, name in enumerate(others):
            row = statistics.contrast(first, data[name]["z"], strata, samples=samples, seed=seed + 100 + number)
            contrasts.append({"family": "secondary", "method": name, "label": labels.get(name, name), **row,
                              "holm_p": None, "family_size": None})
    configurations = [_configuration(case) for case in cases]
    table = {name: statistics.by_group(item["z"], configurations) for name, item in data.items()}
    blocks = sorted(set(configurations))
    friedman = statistics.friedman({name: [values[b] for b in blocks] for name, values in table.items()},
                                   alpha=settings["alpha"])
    out = {
        "panel": record["panel"],
        "cases": len(cases),
        "main": main,
        "reference_rule": reference,
        "reference_mean": reference_mean,
        "summary": summary,
        "contrasts": contrasts,
        "configurations": {"names": blocks, "means": table},
        "friedman": friedman,
    }
    if record["panel"] == "tiny":
        out["bounds"] = bound_gaps(record, data)
    return out


def bound_gaps(record, data):
    """Distance of every solver from the clairvoyant lower bounds of the tiny cases."""
    stored = exact.bounds()
    bound = np.array([stored[case["instance_id"]]["lower_bound"] for case in record["cases"]])
    proven = np.array([stored[case["instance_id"]]["proven_optimal"] for case in record["cases"]])
    rows = []
    for name, item in data.items():
        gap = item["z"] - bound
        rows.append({
            "solver": name,
            "mean_gap_minutes": float(gap.mean()),
            "share_at_bound": float(np.mean(gap <= 1e-6)),
            "below_bound": int(np.count_nonzero(gap < -1e-6)),
        })
    return {"cases": int(bound.size), "bounds_proven_optimal": int(proven.sum()),
            "mean_bound_minutes": float(bound.mean()), "solvers": rows}


def usage(stage, results):
    """Spending and final program size by method."""
    out = []
    for name in search.methods(stage.study):
        records = [record for (method, _), record in sorted(results.items()) if method == name]
        if not records:
            continue
        ledger = [r["ledger"] for r in records]
        derived = sum(item["derived_orders"] for item in ledger)
        simulated = sum(item["simulated_orders"] for item in ledger)

        def mean(function):
            return float(np.mean([function(r) for r in records]))

        out.append({
            "method": name,
            "runs": len(records),
            "planned_runs": len(stage.tasks([name])),
            "calls": mean(lambda r: r["calls"]),
            "output_tokens_charged": mean(lambda r: r["tokens"]["output_tokens_charged"]),
            "reasoning_tokens": mean(lambda r: r["tokens"]["reasoning_tokens"]),
            "content_tokens": mean(lambda r: r["tokens"]["content_tokens"]),
            "prompt_tokens": mean(lambda r: r["tokens"]["prompt_tokens"]),
            "cached_prompt_tokens": mean(lambda r: r["tokens"]["cached_prompt_tokens"]),
            "truncated_calls": int(sum(r["truncated_calls"] for r in records)),
            "model_seconds": mean(lambda r: sum(c["seconds"] for c in r["charges"])),
            "simulated_orders": mean(lambda r: r["ledger"]["simulated_orders"]),
            "derived_share": derived / (derived + simulated) if derived + simulated else 0.0,
            "leaves": mean(lambda r: r["complexity"]["leaves"]),
            "switches": mean(lambda r: r["complexity"]["switches"]),
            "expression_nodes": mean(lambda r: r["complexity"]["expression_nodes"]),
            "outputs": mean(lambda r: len(r["programs"])),
            "stopped": dict(Counter(str(r.get("stopped")) for r in records)),
            "budget": records[0]["budget"],
        })
    return out


def _bin(share):
    for low, high in COVERAGE_BINS:
        if (share == 0.0 and high == 0.0) or (low < share <= high and high > 0.0):
            return f"{low:g}-{high:g}" if high else "0"
    raise ValueError(share)


def _spearman(pairs):
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    if len(pairs) < 5 or len({x for x, _ in pairs}) < 2 or len({y for _, y in pairs}) < 2:
        return {"n": len(pairs), "rho": None, "p_value": None}
    result = scipy_stats.spearmanr([x for x, _ in pairs], [y for _, y in pairs])
    return {"n": len(pairs), "rho": float(result.statistic), "p_value": float(result.pvalue)}


def mechanism(stage, results):
    """Pre-specified mechanism analysis of PCE and its ablations, from the design records.

    Only design-time cases enter: the switching coverage of conditional
    children and their effects, the promotions by kind of child and by
    operator, the episodes saved by exact equivalence and the simplification
    of the incumbent.
    """
    out = []
    for name in search.methods(stage.study):
        if stage.method(name)["algorithm"] != "pce":
            continue
        runs = [(index, record) for (method, index), record in sorted(results.items()) if method == name]
        if not runs:
            continue
        children, stages = Counter(), {}
        promotions, operators = Counter(), Counter()
        bins = {(f"{low:g}-{high:g}" if high else "0"): Counter() for low, high in COVERAGE_BINS}
        estimates = {label: [] for label in bins}
        coverage_effect, coverage_estimate = [], []
        simplification = Counter()
        rounds = 0
        for index, _ in runs:
            directory = stage.directory(name, index) / "records"
            for path in sorted(directory.glob("round-*.json")):
                record = read_json(path)
                rounds += 1
                for edit in record["edits"]:
                    for kind in ("unconditional", "conditional"):
                        child = edit.get(kind)
                        if child is None:
                            continue
                        children[kind] += 1
                        stages.setdefault(kind, Counter())[child["stage"]] += 1
                        if child["stage"] == "promoted":
                            promotions[kind] += 1
                            operators[edit["operator"]] += 1
                        if kind == "conditional":
                            label = _bin(child["switching_cases_share"])
                            bins[label]["children"] += 1
                            bins[label][child["stage"]] += 1
                            if child.get("estimate_minutes") is not None:
                                estimates[label].append(abs(child["estimate_minutes"]))
                            coverage_estimate.append((child["positive_events_share"],
                                                      None if child.get("estimate_minutes") is None
                                                      else abs(child["estimate_minutes"])))
                            coverage_effect.append((child["positive_events_share"],
                                                    child.get("validation_difference_minutes")))
                if record["simplification"]:
                    simplification["attempts"] += 1
                    simplification["candidates"] += len(record["simplification"])
                    accepted = sum(c["stage"] == "promoted" for c in record["simplification"])
                    simplification["accepted"] += accepted
                    promotions["simplified"] += accepted
        ledger = [record["ledger"] for _, record in runs]
        derived = sum(item["derived_orders"] for item in ledger)
        simulated = sum(item["simulated_orders"] for item in ledger)
        out.append({
            "method": name,
            "runs": len(runs),
            "rounds": rounds,
            "children": dict(children),
            "stages": {kind: dict(counter) for kind, counter in stages.items()},
            "promotions": {kind: promotions[kind] for kind in ("unconditional", "conditional", "simplified")},
            "promotions_by_operator": dict(operators),
            "coverage_bins": [
                {"switching_cases_share": label, "children": counter["children"],
                 "never_positive": counter["condition never positive"],
                 "reached_validation": sum(counter[k] for k in VALIDATION_STAGES),
                 "promoted": counter["promoted"],
                 "mean_absolute_estimate": float(np.mean(estimates[label])) if estimates[label] else None}
                for label, counter in bins.items()
            ],
            "coverage_and_screening_estimate": _spearman(coverage_estimate),
            "coverage_and_validation_difference": _spearman(coverage_effect),
            "simplification": {k: simplification[k] for k in ("attempts", "candidates", "accepted")},
            "episodes_simulated": int(sum(item["simulated"] for item in ledger)),
            "episodes_derived": int(sum(item["derived"] for item in ledger)),
            "derived_orders_share": derived / (derived + simulated) if derived + simulated else 0.0,
            "final_leaves": float(np.mean([record["complexity"]["leaves"] for _, record in runs])),
        })
    return out


def convergence(results):
    """Design-time trajectory of every run: spending and validation result of its output."""
    out = {}
    for (method, index), record in sorted(results.items()):
        out.setdefault(method, []).append({
            "index": index,
            "steps": [[step["calls"], step["simulated_orders"], step["validation_mean_tardiness"]]
                      for step in record["trajectory"]],
            "budget": record["budget"],
        })
    return out


FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def convergence_table(results, order):
    """Validation result of the output at fractions of the simulation spending of a run.

    At fraction f the output is the last program that became the output while
    the run had spent at most f of its final simulated orders (the starting
    program at f = 0). The values are means over the runs of a method; a
    method is left out when a run has an output without a complete validation
    result.
    """
    rows = []
    for name in order:
        runs = [record for (method, _), record in sorted(results.items()) if method == name]
        if not runs:
            continue
        table = []
        for record in runs:
            steps = record["trajectory"]
            total = record["ledger"]["simulated_orders"]
            values = []
            for fraction in FRACTIONS:
                reached = [step for step in steps if step["simulated_orders"] <= fraction * total] or steps[:1]
                values.append(reached[-1]["validation_mean_tardiness"])
            table.append(values)
        if any(value is None for values in table for value in values):
            continue
        rows.append({"method": name, "runs": len(runs),
                     "values": [float(np.mean([values[i] for values in table])) for i in range(len(FRACTIONS))]})
    return {"fractions": list(FRACTIONS), "methods": rows}


def deployment(results, primary):
    """The run of the primary method whose final program is best on the validation cases."""
    candidates = []
    for (method, index), record in sorted(results.items()):
        value = record["trajectory"][-1]["validation_mean_tardiness"]
        if method == primary and value is not None:
            candidates.append((value, index))
    if not candidates:
        return None
    value, index = min(candidates)
    record = results[primary, index]
    return {"method": primary, "index": index, "validation_mean_tardiness": value,
            "program_id": record["program_id"], "program": record["program"],
            "complexity": record["complexity"]}


def pilot_decisions(stage, panel, record, settings, order, reference):
    """The pre-written pilot rules: components to keep and the size of the confirmatory panel."""
    data = matrices(record, order)
    primary = settings["primary"]
    if primary not in data:
        return None
    first = data[primary]["z"]
    components = []
    for name in settings["family"]:
        if name in data and stage.method(name)["role"] == "ablation":
            other = data[name]["z"]
            difference = float(first.mean() - other.mean())
            effect = statistics.a12(first.mean(axis=1), other.mean(axis=1))
            components.append({"ablation": name, "difference": difference, "a12": effect,
                               "visible_effect": bool(difference < 0 and effect > 0.5)})
    out = {"panel": panel, "components": components, "panel_size": None}
    # A variance needs two runs: contrasts with fewer runs are left out of the rule.
    members = {name: data[name]["z"] for name in settings["family"]
               if name in data and data[name]["z"].shape[0] >= 2}
    rule = settings["panel_size"]
    configurations = [_configuration(case) for case in record["cases"]]
    enough_cases = min(Counter(configurations).values()) >= 2
    if enough_cases and members and first.shape[0] >= 2 and reference in data:
        out["panel_size"] = statistics.panel_size(
            first, members, configurations, float(data[reference]["z"].mean()),
            runs=rule["runs"], cases_per_configuration=rule["cases_per_configuration"],
            power=rule["power"], alpha=settings["alpha"], relative_difference=rule["relative_difference"])
        out["panel_size"]["contrasts"] = list(members)
    return out


def analyze(stage):
    """The complete analysis of a stage as one dictionary."""
    settings = stage.study["analysis"]
    order = search.methods(stage.study)
    labels = {name: stage.method(name)["label"] for name in order}
    results = stage.results()
    _, reference = tuning.tuned(stage.study)
    panels, stale = {}, []
    names = list(stage.settings["test_panels"])
    for number, name in enumerate(names):
        record = evaluation.load(stage, name)
        known = {(run["method"], run["index"]): run["program_id"] for run in record["runs"]}
        current = {key: value["program_id"] for key, value in results.items()}
        if known != current:
            stale.append(name)
        panels[name] = panel_analysis(record, settings, order, labels, reference, main=number == 0)
    charges = [charge for record in results.values() for charge in record["charges"]]
    planned = stage.tasks()
    out = {
        "stage": stage.name,
        "namespace": stage.namespace,
        "protocol": protocol.state(),
        "offline": stage.offline,
        "primary": settings["primary"],
        "family": settings["family"],
        "labels": labels,
        "runs_planned": len(planned),
        "runs_complete": len(results),
        "missing_runs": [list(task) for task in planned if task not in results],
        "evaluation_out_of_date": stale,
        "panels": panels,
        "usage": usage(stage, results),
        "tokens_by_role": statistics.token_statistics(charges, factor=settings["token_limit_factor"]),
        "truncated_share_limit": settings["truncated_share_limit"],
        "mechanism": mechanism(stage, results),
        "convergence": convergence(results),
        "convergence_table": convergence_table(results, order),
        "deployment": deployment(results, settings["primary"]),
        "pilot": None,
    }
    if stage.name != "confirmatory":
        out["pilot"] = pilot_decisions(stage, names[0], evaluation.load(stage, names[0]), settings, order, reference)
    return out
