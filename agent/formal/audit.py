"""Independently audit order scores, evolutionary records and online information."""

import csv
import gzip
import hashlib
import json
import math
import operator
import shutil

from agent.paper.storage import json_digest, read_json

from .protocol import EPS, GENERATIVE, METHODS, PCE_ARMS, PCE_PROFILE, immutable
from .selection import deployed
from .tables import csv_file


def verify_order_scores(root, reg, frozen, split, summary):
    """Rebuild the public table from due and completion times, independent of the simulator."""
    folder = root / "results" / split
    with (folder / "per-case.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    recorded = {(row["case"], row["method"]): row for row in rows}
    cases = reg["panels"][split]
    if len(recorded) != len(rows) or len(rows) != len(METHODS) * len(cases):
        raise ValueError("Incomplete independent reconstruction panel")
    if len(summary["methods"]) != len(METHODS) or {
        row["method"] for row in summary["methods"]
    } != set(METHODS):
        raise ValueError("Aggregate method roster differs from registration")
    trajectories = orders_checked = 0
    case_minima = {m: 0 for m in METHODS}
    totals = {m: [] for m in METHODS}

    def fingerprint(obj):
        return hashlib.sha256(
            json.dumps(obj, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    for spec in cases:
        case_id = spec["instance_id"]
        case_file = fingerprint(case_id)[:24] + ".json.gz"
        count = spec["parameters"]["instance_parameters"]["J"]
        cache, values = {}, {}
        case_order_signature = None
        for method in METHODS:
            config = frozen["catalog"][frozen["methods"][method]]
            seeds = reg["online_seeds"] if method == "RH-ALNS" else [config["seed"]]
            repetitions = []
            for seed in seeds:
                desc = {**config, "seed": seed}
                key = fingerprint(desc)
                if key not in cache:
                    path = root / "episodes" / key[:24] / case_file
                    with gzip.open(path, "rt", encoding="utf8") as stream:
                        witness = json.load(stream)
                    receipt, orders = witness["row"], witness["orders"]
                    if (
                        receipt["solver"] != key
                        or receipt["case"] != case_id
                        or receipt["seed"] != seed
                        or receipt["identity"]
                        != fingerprint([spec, desc, "formal-unweighted-minutes-1"])
                        or len(orders) != count
                        or len({o[0] for o in orders}) != count
                    ):
                        raise ValueError(
                            f"Incorrect order witness for {method} on {case_id}"
                        )
                    signature = (
                        receipt["data_hash"],
                        sorted((o[0], o[1]) for o in orders),
                    )
                    if (
                        case_order_signature is not None
                        and signature != case_order_signature
                    ):
                        raise ValueError(
                            f"Order set or due dates differ between solvers on {case_id}"
                        )
                    case_order_signature = signature
                    tardiness = []
                    for _, due, finish, saved_tardy in orders:
                        if not all(map(math.isfinite, (due, finish, saved_tardy))):
                            raise ValueError("Non-finite order measurement")
                        actual = max(finish - due, 0.0)
                        if abs(actual - saved_tardy) > EPS:
                            raise ValueError(
                                f"Incorrect recorded order tardiness on {case_id}"
                            )
                        tardiness.append(actual)
                    cache[key] = math.fsum(tardiness) / count
                    if not math.isclose(
                        cache[key], receipt["z"], rel_tol=0.0, abs_tol=EPS
                    ):
                        raise ValueError(f"Incorrect case objective on {case_id}")
                    trajectories += 1
                    orders_checked += count
                repetitions.append(cache[key])
            value = math.fsum(repetitions) / len(repetitions)
            row = recorded[case_id, method]
            if (
                len(repetitions) != int(row["online_runs"])
                or not math.isclose(
                    value, float(row["mean_tardiness"]), rel_tol=0.0, abs_tol=EPS
                )
                or row["cell"] != spec["cell"]
                or row["size"] != spec["size"]
            ):
                raise ValueError(f"Incorrect reported score for {method} on {case_id}")
            values[method] = value
            totals[method].append(value)
        best = min(values.values())
        for method, value in values.items():
            case_minima[method] += int(value <= best + EPS)
    for row in summary["methods"]:
        m = row["method"]
        if (
            row["case_best"] != case_minima[m]
            or not math.isclose(
                row["mean_tardiness"],
                math.fsum(totals[m]) / len(cases),
                rel_tol=0.0,
                abs_tol=EPS,
            )
            or row["cases"] != len(cases)
        ):
            raise ValueError(f"Aggregate score or tie count differs for {m}")
    return immutable(
        folder / "order-audit.json",
        dict(
            method_cases=len(rows),
            cases=len(cases),
            deployment_schedules=trajectories,
            order_completions_checked=orders_checked,
            methods=len(METHODS),
            case_best=case_minima,
        ),
    )


def verify_design_records(root, reg):
    """Independently verify cold starts, paired panel commitments and actual round budgets."""
    founders, requests, panels = set(), set(), {}
    peaks = dict.fromkeys(reg["budgets"], 0)
    nrounds = calls = 0
    methods = PCE_ARMS if reg["profile"] == PCE_PROFILE else GENERATIVE
    for method in methods:
        for seed in reg["seeds"]:
            previous = None
            for generation in range(1, reg["rounds"] + 1):
                directory = (
                    root / "variants" / method / f"seed-{seed}" / f"r{generation:02}"
                )
                record = read_json(directory / "round.json")
                digest = record.pop("record_hash")
                ident = record["identity"]
                if (
                    digest != json_digest(record)
                    or record["previous_record_hash"] != previous
                    or (
                        ident["study"],
                        ident["method"],
                        ident["seed"],
                        ident["generation"],
                    )
                    != (reg["study"], method, seed, generation)
                ):
                    raise ValueError(f"Invalid design record chain at {directory}")
                previous = digest
                founders.add(record["founder"])
                key = (seed, generation)
                if panels.setdefault(key, ident["panel_hash"]) != ident["panel_hash"]:
                    raise ValueError(f"Methods used different panels on {key}")
                nrounds += 1
                budget = record["budget"]
                for field, maximum in reg["budgets"].items():
                    if not 0 <= budget[field] <= maximum:
                        raise ValueError(f"Round exceeded {field} at {directory}")
                    peaks[field] = max(peaks[field], budget[field])
                calls += budget["calls"]
                for inner in record["inner"]:
                    if (
                        reg["profile"] in ("formal", PCE_PROFILE)
                        and inner["source"] != "official-deepseek"
                    ):
                        raise ValueError(
                            "A formal round contains a non-provider response"
                        )
                    if inner["request_hash"] in requests:
                        raise ValueError(
                            "Distinct inner design requests share an identity"
                        )
                    requests.add(inner["request_hash"])
    if len(founders) != 1 or len(set(panels.values())) != len(panels):
        raise ValueError(
            "Cold starts or independent design panels do not match the registration"
        )
    return immutable(
        root / "design-audit.json",
        dict(
            study=reg["study"],
            completed_rounds=nrounds,
            independent_chains=len(methods) * len(reg["seeds"]),
            paired_development_panels=len(panels),
            reviewed_unique_replies=len(requests),
            common_cold_program=founders.pop(),
            logical_inner_calls=calls,
            registered_logical_call_limit=nrounds * reg["budgets"]["calls"],
            largest_observed_round=peaks,
            registered_round_limits=reg["budgets"],
        ),
    )


def audit_outer_activation(root, reg, dest):
    """Replay both switch settings from each original plan and its observed development state."""
    details, groups = [], {}
    for method in ("always", "adaptive"):
        distinct = set()
        for seed in reg["seeds"]:
            for generation in range(1, reg["rounds"] + 1):
                folder = (
                    root / "variants" / method / f"seed-{seed}" / f"r{generation:02}"
                )
                request = read_json(folder / "outer-request.json")
                answer = read_json(folder / "outer-plan.json")
                actual = read_json(folder / "round.json")["workflow"]
                if not (
                    request["request_hash"]
                    == answer["request_hash"]
                    == actual["request_hash"]
                ):
                    raise ValueError(
                        f"Outer plan and observed record differ at {folder}"
                    )
                unconditional, conditional = (
                    dict(request["base_workflow"]),
                    dict(request["base_workflow"]),
                )
                matched = applied = 0
                entries = answer["plan"]["edits"]
                for edit, recorded in zip(entries, actual["edits"], strict=True):
                    if any(recorded[k] != edit[k] for k in ("field", "value", "when")):
                        raise ValueError(f"Outer edit order differs at {folder}")
                    when = edit["when"]
                    if when["op"] not in {"lt", "le", "eq", "ge", "gt"}:
                        raise ValueError("Unregistered outer predicate")
                    observed = request["metrics"][when["metric"]]
                    match = getattr(operator, when["op"])(observed, when["value"])
                    active = method == "always" or match
                    if (observed, match, active) != (
                        recorded["observed"],
                        recorded["matched"],
                        recorded["applied"],
                    ):
                        raise ValueError(f"Outer predicate trace differs at {folder}")
                    matched += match
                    applied += active
                    unconditional[edit["field"]] = edit["value"]
                    if match:
                        conditional[edit["field"]] = edit["value"]
                deployed_flow = unconditional if method == "always" else conditional
                if actual["active"] != deployed_flow:
                    raise ValueError(f"Effective outer workflow differs at {folder}")
                distinct.add(json_digest(deployed_flow))
                details.append(
                    dict(
                        method=method,
                        design_seed=seed,
                        generation=generation,
                        requested=len(entries),
                        predicate_true=matched,
                        applied=applied,
                        suppressed=len(entries) - applied,
                        same_plan_switch_changes_workflow=unconditional != conditional,
                        always_workflow=json_digest(unconditional),
                        conditional_workflow=json_digest(conditional),
                    )
                )
        series = [r for r in details if r["method"] == method]
        groups[method] = dict(
            rounds=len(series),
            distinct_workflows=len(distinct),
            **{
                k: sum(r[k] for r in series)
                for k in (
                    "requested",
                    "predicate_true",
                    "applied",
                    "suppressed",
                    "same_plan_switch_changes_workflow",
                )
            },
        )
    audit = immutable(
        root / "outer-activation-audit.json", dict(study=reg["study"], methods=groups)
    )
    shutil.copyfile(
        root / "outer-activation-audit.json", dest / "outer-activation-audit.json"
    )
    csv_file(dest / "outer-activation.csv", details)
    return audit


def verify_release_prefixes(root, reg, frozen, workers=1):
    """Replay matched observable histories after postponing and appending future orders."""
    from concurrent.futures import ProcessPoolExecutor
    from itertools import repeat

    from .simulation import prefix_equal

    opening = read_json(root / "test-opening.json")
    keys = set(frozen["methods"].values()) | set(frozen["runs"].values())
    policies = {
        json_digest(d): d
        for key in keys
        for d in deployed(frozen["catalog"][key], reg["online_seeds"])
    }
    if (
        frozen["registry"] != json_digest(reg)
        or opening["freeze"] != json_digest(frozen)
        or set(opening["solver_hashes"]) != set(policies)
    ):
        raise ValueError(
            "Future-order audit and test opening have different deployments"
        )
    # The first registered case in each panel and order count is chosen without scores.
    cases = {}
    for split in ("blind", "transfer"):
        for case in reg["panels"][split]:
            n = case["parameters"]["instance_parameters"]["J"]
            cases.setdefault((split, n), case)
    pairs = [(key, case) for key in sorted(policies) for case in cases.values()]
    scope = dict(
        freeze=opening["freeze"],
        registration=json_digest(reg),
        solvers=sorted(policies),
        instances=[c["instance_id"] for c in cases.values()],
    )
    path = root / "results" / "online-information.json"
    if path.is_file():
        existing = read_json(path)
        checked = {(r["solver"], r["case"]) for r in existing["checks"]}
        expected = {(k, c["instance_id"]) for k, c in pairs}
        if (
            existing["scope"] != scope
            or checked != expected
            or len(checked) != len(existing["checks"])
            or any(
                type(r["paired_decisions"]) is not int or r["paired_decisions"] < 1
                for r in existing["checks"]
            )
            or sum(r["paired_decisions"] for r in existing["checks"])
            != existing["total_paired_decisions"]
        ):
            raise ValueError("Incomplete cached online information audit")
        return existing
    args = (repeat(root), (policies[key] for key, _ in pairs), (c for _, c in pairs))
    if workers == 1:
        counts = list(map(prefix_equal, *args))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            counts = list(pool.map(prefix_equal, *args))
    if min(counts) < 1:
        raise ValueError("Empty observable decision history")
    checks = [
        dict(solver=key, case=case["instance_id"], paired_decisions=n)
        for (key, case), n in zip(pairs, counts, strict=True)
    ]
    return immutable(
        path, dict(scope=scope, checks=checks, total_paired_decisions=sum(counts))
    )
