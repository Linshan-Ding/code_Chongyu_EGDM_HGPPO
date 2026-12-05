"""Cold, isolated offline evolution on paired case-level tardiness in minutes."""

import math
import random
from copy import deepcopy
from pathlib import Path
from statistics import mean

from filelock import FileLock

from agent.design.calendar_planner import ORDER
from agent.design.framework_edits import decode_leaf
from agent.design.programs import EDGE, OBS, sites
from agent.paper.evolution_policy import (
    DISPATCH,
    FORECASTS,
    GATE,
    LAYOUT,
    SEED,
)
from agent.paper.storage import json_digest, read_json

from .confirmation import (
    all_valid,
    compare_panels,
    confirm_variants,
    discover,
    nominate,
    promote,
)
from .design_client import PendingInner, parse_reply, request_inner, transport_totals
from .outer import (
    ALLOCATIONS,
    DEFAULT_WORKFLOW,
    OUTER_METHODS,
    TOKEN_SPLITS,
    accepted_outer,
    diagnostic_fixture_outer,
    randomized_workflow,
    resolve_outer,
    round_dir,
    submit_outer,
    write_request,
)
from .protocol import (
    GENERATIVE,
    LIMIT,
    PCE_ARMS,
    PCE_PROFILE,
    PHASES,
    STUDY,
    immutable,
    seed_for,
)
from .simulation import descriptor
from .variation import collect_edits

SCHEMA = 1
POPULATION_LIMIT = {"paired-program": 6, "idea-program": 3, "edge-priority": 3}
VARIATION = {
    "mixed": ("local", "crossover", "rewrite", "transfer"),
    "structural": ("structure", "rewrite", "structure", "transfer"),
    "parameters": ("parameters",) * 4,
    "recombination": ("crossover", "crossover", "local", "rewrite"),
}
DIAGNOSE = (
    "Diagnose this seed's development evidence for an online human/robot assembly scheduler. "
    "Every case measures the arithmetic mean of completed-order max(0, completion minus due) in minutes, "
    "with equal order weights. Lower is better. Values and differences summarize the same named panels. "
    "Only released orders and current physical resources are observable online. Give a testable design "
    "hypothesis of at most 400 characters under the JSON key hypothesis. For edge-priority search use "
    "the stronger and weaker programs compared on identical cases, explain the scheduling behavior that "
    "might account for the difference and identify a trait to retain or correct. In the cold round reason "
    "from the supplied public starting program and task, since no comparative evidence exists yet."
)
DESIGN = (
    "Create executable variations for an online scheduler minimizing unweighted mean tardiness minutes. "
    'Return one JSON object {"edits":[...]} with one object per listed slot. Use the supplied slot, '
    "parent and operator. idea is a concise explanation of plausible scheduling behavior. The legal "
    "numeric expression grammar is +, -, *, /, min, max, abs, log1p, numeric constants and listed "
    "variables. min/max each take two arguments. Use only visible information and do not encode case "
    'identities. Keep JSON compact. Use {"slot":number,"skip":true} for an intentionally empty slot.'
)
PLANNER = (
    " The object contains slot, idea and changes, a mapping of changed planner fields only. "
    "For crossover also provide copy equal to dispatch, migration, or prediction. It copies that donor "
    "block before changes. local and parameters retain the planning family. parameters changes only "
    "numeric settings; structure changes a structural field. Explore, rewrite and transfer can change "
    "the family. Projection forecasts and simulates feasible layouts; calendar inserts visible routes "
    "into the feasible gaps of candidate layouts. Maximize dispatch. Minimize layout and calendar order. "
    "A positive gate allows migration. Increase terminal performance rather than a surrogate score."
)
PAIR = (
    " Also provide a condition expression using the listed observable guard variables. The same edit is "
    "compiled as U without its new guard, and H enabled only when condition is positive, with the exact "
    "parent as its other branch. Suggest a condition tied to the mechanism of that edit."
)
IDEA = (
    " Explore different scheduling ideas, recombine promising parent and donor mechanisms, improve the "
    "structure of an existing idea, or tune only its numerical parameters as assigned. The population "
    "stores each idea paired with its compiled program."
)
PRIORITY = (
    " Each edit contains slot, idea and priority. priority is an expression whose score is maximized "
    "over currently feasible operation-cell edges. After choosing an edge the feasible set is refreshed. "
    "The common public migration program is fixed. Use stronger-versus-weaker scheduling evidence to "
    "preserve beneficial traits and correct inferior ones in the reflect and recombine slots."
)


def _cold():
    base = descriptor(deepcopy(SEED))
    return json_digest(base), {
        "descriptor": base,
        "generation": 0,
        "idea": "Public cold program",
        "operator": "cold",
        "parents": [],
    }


def _representation(method):
    return {"eoh": "idea-program", "evodr": "edge-priority"}.get(
        method, "paired-program"
    )


def _panels(registry, seed, generation):
    panels = {
        name: registry["panels"][f"{seed}/r{generation:02d}/{name}"] for name in PHASES
    }
    ids = [case["instance_id"] for cases in panels.values() for case in cases]
    if (
        any(len(panels[p]) != n for p, n in PHASES.items())
        or any(not isinstance(cid, str) or not cid for cid in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(
            "Evolution requires distinct registered cases on each development panel"
        )
    return panels


def _record(path):
    result = read_json(path)
    body = {k: v for k, v in result.items() if k != "record_hash"}
    if (
        result.get("status") != "complete"
        or result.get("record_hash") != json_digest(body)
        or result.get("schema") != SCHEMA
    ):
        raise ValueError(f"Invalid completed evolution record: {path}")
    return result


def _history(root, method, seed, through):
    records, previous = [], None
    for generation in range(1, through + 1):
        path = round_dir(root, method, seed, generation) / "round.json"
        record = _record(path)
        identity = record["identity"]
        if (identity["method"], identity["seed"], identity["generation"]) != (
            method,
            seed,
            generation,
        ) or record["previous_record_hash"] != previous:
            raise ValueError(f"Evolution checkpoint chain mismatch: {path}")
        records.append(record)
        previous = record["record_hash"]
    return records


def archive_candidates(root, method, seed, through):
    """Return the distinct cold and historically admitted population members."""
    if type(through) is not int or through < 0:
        raise ValueError("Archive cutoff must be a nonnegative integer")
    round_dir(root, method, seed, max(1, through))
    cold_key, cold_member = _cold()
    archive = {cold_key: cold_member["descriptor"]}
    for record in _history(root, method, seed, through):
        if (
            set(record["pool"]) != set(record["population"])
            or record["founder"] != cold_key
        ):
            raise ValueError("Population commitment differs from the completed round")
        for key, member in record["population"].items():
            if json_digest(member["descriptor"]) != key:
                raise ValueError("Population descriptor identity mismatch")
            archive[key] = member["descriptor"]
    return archive


def _metrics(identity, history, population):
    last = history[-1]["feedback"] if history else {}
    idle = 0
    for record in reversed(history):
        if record["promotion"]["changed"]:
            break
        idle += 1
    return {
        "round": identity["generation"],
        "completed_rounds": len(history),
        "population_size": len(population),
        "promotion_streak_without_change": idle,
        "last_compile_rate": last.get("compile_rate", 0.0),
        "last_eligible": last.get("eligible", 0),
        "last_panel_disagreement": last.get("panel_disagreement", 0.0),
        "last_trace_match": last.get("trace_match", 0.0),
        "last_promotion_delta_minutes": last.get("promotion_delta_minutes", 0.0),
    }


def _evidence(history, pool, population, incumbent):
    return {
        "incumbent": incumbent,
        "population": [
            {
                "key": key,
                "generation": population[key]["generation"],
                "idea": population[key]["idea"],
                "editable_leaves": len(
                    list(sites(population[key]["descriptor"]["evolved"]))
                ),
            }
            for key in pool
        ],
        "recent_rounds": [
            {"generation": r["generation"], **r["feedback"]} for r in history[-4:]
        ],
    }


def _workflow(directory, identity, history, population, pool, incumbent):
    method = identity["method"]
    if method not in (*OUTER_METHODS, "random-workflow"):
        label = {
            **dict.fromkeys(PCE_ARMS, "preregistered-pooled"),
            "eoh": "preregistered-eoh",
            "evodr": "preregistered-evodr",
        }[method]
        return {
            "source": label,
            "base": DEFAULT_WORKFLOW,
            "active": DEFAULT_WORKFLOW,
            "edits": [],
        }
    base = history[-1]["workflow"]["active"] if history else DEFAULT_WORKFLOW
    metrics = _metrics(identity, history, population)
    if method == "random-workflow":
        return randomized_workflow(identity, base, metrics)
    request = write_request(
        directory,
        identity,
        base,
        metrics,
        _evidence(history, pool, population, incumbent),
    )
    submission = accepted_outer(directory, request)
    if submission is None and identity["execution"] == "diagnostic-fixture":
        submission = diagnostic_fixture_outer(request)
        submit_outer(
            directory.parents[3],
            method,
            identity["seed"],
            identity["generation"],
            submission,
        )
    if submission is None:
        return {
            "status": "awaiting_outer",
            "identity": identity,
            "request_hash": request["request_hash"],
            "outer_request": str(directory / "outer-request.json"),
        }
    return resolve_outer(submission, base, metrics, method)


def _choose(rule, options, newest, rng):
    if rule == "newest":
        return min(options, key=lambda key: (-newest[key], key))
    if rule == "seeded-pool":
        return rng.choice(options)
    return options[0]


def _parent_selection(identity, active, population, pool, incumbent, cold):
    oldest = {key: item["generation"] for key, item in population.items()}
    method = (
        PCE_ARMS[0] if identity.get("profile") == PCE_PROFILE else identity["method"]
    )
    rng_seed = seed_for(
        f"{identity['study']}/{method}/{identity['seed']}/{identity['generation']}/parents"
    )
    rng = random.Random(rng_seed)
    rule = active["parent_rule"]
    options = (
        ([key for key in pool if key != incumbent] or pool)
        if rule == "recent-best"
        else pool
    )
    requested = (
        incumbent if rule == "incumbent" else _choose(rule, options, oldest, rng)
    )
    legal = [
        key
        for key in pool
        if len(list(sites(population[key]["descriptor"]["evolved"]))) < 12
    ]
    parent = requested if requested in legal else (legal or [cold])[0]
    donor_options = [key for key in pool if key != parent]
    if active["donor_rule"] == "cold" and cold != parent:
        donor = cold
    elif donor_options:
        donor = _choose(active["donor_rule"], donor_options, oldest, rng)
    else:
        donor = None
    return {
        "requested": requested,
        "parent": parent,
        "donor": donor,
        "rng_seed": rng_seed,
        "parent_rule": active["parent_rule"],
        "donor_rule": active["donor_rule"],
        "parent_fallback": "guarded program reached its leaf cap"
        if parent != requested
        else None,
    }


def _contracts(representation, selection, active, pool):
    parent, donor = selection["parent"], selection["donor"]
    if representation == "paired-program":
        cfg = ALLOCATIONS[active["allocation"]]
        operators = VARIATION[active["variation"]][: cfg["slots"]]
        tasks = [(op, parent, donor if op == "crossover" else None) for op in operators]
        count = cfg["confirm_pairs"]
        bound = 4 * (2 * len(tasks) + 2) + 8 * (2 * count + 1)
    else:
        operators = (
            ("explore", "crossover", "structure", "parameters", "explore")
            if representation == "idea-program"
            else ("explore", "reflect", "recombine", "reflect", "explore")
        )
        tasks = []
        for slot, op in enumerate(operators):
            p = pool[slot % len(pool)]
            d = (
                next((key for key in pool if key != p), None)
                if op in ("crossover", "recombine")
                else None
            )
            tasks.append((op, p, d))
        count = (
            LIMIT["candidate_episodes"] - 4 * (len(tasks) + len(pool)) - 8 * len(pool)
        ) // 8
        bound = 4 * (len(tasks) + len(pool)) + 8 * (count + len(pool))
    if count < 1 or bound > LIMIT["candidate_episodes"]:
        raise ValueError("Invalid simulation allocation for this evolution round")
    slots = []
    for slot, (op, p, d) in enumerate(tasks):
        effective = op
        if op in ("crossover", "recombine") and d is None:
            effective = "explore"
        slots.append(
            {
                "slot": slot,
                "operator": effective,
                "requested_operator": op,
                "parent": p,
                "donor": d,
            }
        )
    return slots, {
        "design_slots": len(slots),
        "confirmation_count": count,
        "candidate_episode_bound": bound,
    }


def _prompt_task(task, catalog, representation):
    packet = dict(task)
    for key in ("parent", "donor"):
        if ancestor := task[key]:
            node = catalog[ancestor]
            body = node["descriptor"]["evolved"]
            packet[key] = {"key": ancestor, "idea": node["idea"], "program": body}
            if representation == "paired-program":
                packet[key]["editable_leaf"] = decode_leaf(next(sites(body))[1])
    return packet


def _language(representation):
    if representation == "edge-priority":
        return {
            "priority_variables": list(EDGE),
            "meaning": {
                "p": "Processing duration divided by shop horizon.",
                "wait": "Zero for currently available feasible edges.",
                "finish": "Duration from the current time to finish divided by horizon.",
                "gain": "Fastest feasible duration minus edge duration divided by horizon.",
                "regret": "Best alternative edge duration minus current duration divided by horizon.",
                "tail": "Lower bound on downstream processing divided by horizon.",
                "slack": "Due minus current time, current duration and downstream bound, normalized by horizon.",
                "relp": "Duration divided by mean feasible edge duration.",
                "queue": "Ready operations per cell.",
            },
        }
    return {
        "variables": {
            "gate": list(GATE),
            "layout": list(LAYOUT),
            "dispatch": list(DISPATCH),
            "order": list(ORDER),
        },
        "guard": list(OBS),
        "families": ["projection", "calendar"],
        "generators": [*FORECASTS, "visible", "urgent"],
        "bounds": {
            "width": "integer 0..8",
            "pairs": "boolean, true requires width >=2",
            "margin": "0..1",
            "arrivals": "integer 0..3",
            "projection": {"starts": [0, 2, 4, 8], "buffer": [0.0, 0.1, 0.25, 0.5]},
            "calendar": {
                "buffer,flow,wait": "0..1",
                "ensemble": "integer 1..3",
                "swaps": "integer 0..4",
            },
        },
    }


def _generate(
    directory,
    identity,
    representation,
    slots,
    catalog,
    workflow,
    evidence,
    *,
    live,
    charges,
):
    caps = TOKEN_SPLITS[workflow["active"]["token_split"]]
    if len(caps) != LIMIT["calls"] or sum(caps.values()) > LIMIT["output_tokens"]:
        raise ValueError("Invalid DeepSeek logical request allocation")

    def ask(role, instruction, packet):
        response, charge = request_inner(
            directory, identity, role, instruction, packet, caps[role], live=live
        )
        charges.append(charge)
        return parse_reply(response)

    packet = {
        "scope": {k: identity[k] for k in ("method", "seed", "generation")},
        "representation": representation,
        "slots": [_prompt_task(task, catalog, representation) for task in slots],
    }
    if identity["profile"] == PCE_PROFILE:
        packet["scope"]["method"] = PCE_ARMS[0]
    diagnosis, error = ask(
        "diagnosis",
        DIAGNOSE,
        {
            **packet,
            "development": evidence,
            "outer_hypothesis": workflow.get("hypothesis"),
        },
    )
    hypothesis = diagnosis.get("hypothesis")
    if not isinstance(hypothesis, str) or not 1 <= len(hypothesis.strip()) <= 400:
        hypothesis = None
        error = error or "No valid diagnosis hypothesis in the reply"
    packet.update(
        {
            "legal": _language(representation),
            "hypothesis": hypothesis,
            "outer_hypothesis": workflow.get("hypothesis"),
            "development": evidence,
        }
    )
    instruction = DESIGN + (
        PRIORITY
        if representation == "edge-priority"
        else PLANNER + (PAIR if representation == "paired-program" else IDEA)
    )
    edits, candidates, first, second = {}, {}, {}, {}
    reply, design_error = ask("design", instruction, packet)
    collect_edits(
        reply,
        slots,
        catalog,
        representation,
        edits,
        candidates,
        first,
        charges[-1]["request_hash"],
        u_only=identity["method"] == "pce-u-only",
    )
    repair_error = None
    if first:
        missing = [task for task in slots if task["slot"] in first]
        task_packet = [
            t | {"error": first[t["slot"]]}
            for t in packet["slots"]
            if t["slot"] in first
        ]
        repair_packet = {
            **packet,
            "slots": task_packet,
            "correction": "Return only these unresolved slots.",
        }
        repair, repair_error = ask("repair", instruction, repair_packet)
        collect_edits(
            repair,
            missing,
            catalog,
            representation,
            edits,
            candidates,
            second,
            charges[-1]["request_hash"],
            u_only=identity["method"] == "pce-u-only",
        )
    return (
        sorted(edits.values(), key=lambda x: x["slot"]),
        candidates,
        {
            "hypothesis": hypothesis,
            "diagnosis_error": error,
            "design_error": design_error,
            "repair_error": repair_error,
            "design_rejections": {str(k): v for k, v in first.items()},
            "repair_rejections": {str(k): v for k, v in second.items()},
            "caps": caps,
        },
    )


def _episode_rows(rows, keys, case_ids):
    if not isinstance(rows, dict) or set(rows) != set(keys):
        raise ValueError("Episode evaluator returned a different set of programs")
    result = {}
    for key in keys:
        records = rows[key]
        by_case = {r["case"]: r for r in records}
        if set(by_case) != set(case_ids) or len(records) != len(case_ids):
            raise ValueError(
                "Episode evaluator must return one row per identical registered case"
            )
        canonical = []
        for case in case_ids:
            row = by_case[case]
            if row.get("solver", key) != key:
                raise ValueError("Episode row refers to a different program")
            if "invalid" in row:
                canonical.append({"case": case, "invalid": str(row["invalid"])[:300]})
                continue
            z, trace = row["z"], row["trace"]
            if (
                type(z) not in (int, float)
                or not math.isfinite(z)
                or z < 0
                or not isinstance(trace, str)
                or not trace
            ):
                raise ValueError("Episode row has invalid tardiness or trace")
            canonical.append({"case": case, "z": float(z), "trace": trace})
        result[key] = canonical
    return result


def _measure(directory, phase, keys, descriptions, cases, evaluate):
    unique = list(dict.fromkeys(keys))
    case_ids = [case["instance_id"] for case in cases]
    payload = {
        "solvers": unique,
        "cases": [
            {"case": cid, "hash": json_digest(case)}
            for cid, case in zip(case_ids, cases, strict=True)
        ],
    }
    folder = directory / "episodes"
    request = immutable(folder / f"{phase}-request.json", payload)
    path = folder / f"{phase}.json"
    if path.exists():
        prior = read_json(path)
        if prior["request_hash"] != json_digest(request) or prior[
            "rows_hash"
        ] != json_digest(prior["rows"]):
            raise ValueError(f"Episode cache integrity failure for {phase}")
        return _episode_rows(prior["rows"], unique, case_ids)
    rows = _episode_rows(
        evaluate([descriptions[k] for k in unique], cases), unique, case_ids
    )
    immutable(
        path,
        {
            "phase": phase,
            "request_hash": json_digest(request),
            "rows_hash": json_digest(rows),
            "rows": rows,
        },
    )
    return rows


def _member_catalog(catalog, candidates, edits, generation):
    result = dict(catalog)
    for edit in edits:
        for version, key in edit["versions"].items():
            if key not in result:
                result[key] = {
                    "descriptor": candidates[key],
                    "generation": generation,
                    "idea": edit["idea"],
                    "operator": edit["operator"],
                    "version": version,
                    "slot": edit["slot"],
                    "parents": [
                        k for k in (edit["parent"], edit["donor"]) if k is not None
                    ],
                }
    return result


def _survive(representation, prior, ranked, eligible, new_incumbent, rows, unavailable):
    if representation == "paired-program":
        order = list(dict.fromkeys([new_incumbent, *eligible, *prior]))
        return [k for k in order if k not in unavailable][
            : POPULATION_LIMIT[representation]
        ]
    survivors, profiles = [], set()
    for key in dict.fromkeys([new_incumbent, *ranked]):
        if key in unavailable:
            continue
        profile = tuple(r["trace"] for phase in ("a", "b") for r in rows[phase][key])
        if representation == "edge-priority" and profile in profiles:
            continue
        profiles.add(profile)
        survivors.append(key)
    return survivors[: POPULATION_LIMIT[representation]]


def _reflection(representation, ranked, rows, catalog):
    if representation != "edge-priority" or len(ranked) < 2:
        return None
    stronger, weaker = ranked[0], ranked[-1]
    evidence = compare_panels(rows, stronger, weaker, "pooled")
    return {
        "stronger": catalog[stronger],
        "weaker": catalog[weaker],
        "stronger_key": stronger,
        "weaker_key": weaker,
        "same_case_contrast": evidence,
    }


def _feedback(
    slots, edits, discovery, quality, ranked, eligible, promotion, reflection, new_pool
):
    candidates = [k for k in ranked if k != promotion["previous_incumbent"]]
    paired = [quality[key]["versus_incumbent"] for key in candidates]
    return {
        "compile_rate": sum(bool(edit["versions"]) for edit in edits) / len(slots),
        "discovery_valid": len(discovery),
        "eligible": len(eligible),
        "discovery_best_delta_minutes": min(
            (s["delta_minutes"] for s in discovery.values()), default=None
        ),
        "trace_match": (
            mean(s["matching_traces"] == s["cases"] for s in discovery.values())
            if discovery
            else 0.0
        ),
        "panel_disagreement": mean(v["panel_disagreement"] for v in paired)
        if paired
        else 0.0,
        "same_case_confirmation": [
            {
                "key": key,
                "a_delta_minutes": quality[key]["versus_incumbent"]["a"][
                    "delta_minutes"
                ],
                "b_delta_minutes": quality[key]["versus_incumbent"]["b"][
                    "delta_minutes"
                ],
                "in_population": key in new_pool,
            }
            for key in candidates
        ],
        "promotion_delta_minutes": promotion["delta_minutes"],
        "promotion_changed": promotion["changed"],
        "reflection": reflection,
    }


def _complete(directory, identity, history, panels, evaluate, *, live):
    method, generation = identity["method"], identity["generation"]
    representation = _representation(method)
    cold, cold_member = _cold()
    previous = history[-1] if history else None
    population = previous["population"] if previous else {cold: cold_member}
    pool = previous["pool"] if previous else [cold]
    incumbent = previous["incumbent"] if previous else cold
    working = {**population, cold: cold_member}
    workflow = _workflow(directory, identity, history, population, pool, incumbent)
    if workflow.get("status") == "awaiting_outer":
        return {
            **workflow,
            "incumbent": incumbent,
            "pool": pool,
            "budget": _budget(directory, []),
        }
    active = workflow["active"]
    evidence = _evidence(history, pool, population, incumbent)
    selection = _parent_selection(identity, active, working, pool, incumbent, cold)
    slots, allocation = _contracts(representation, selection, active, pool)
    charges = []
    try:
        edits, candidates, diagnosis = _generate(
            directory,
            identity,
            representation,
            slots,
            working,
            workflow,
            evidence,
            live=live,
            charges=charges,
        )
    except PendingInner as pending:
        return {
            "status": pending.status,
            "identity": identity,
            "parent": selection["parent"],
            "incumbent": incumbent,
            "pool": pool,
            "error": str(pending),
            "inner_path": str(pending.path),
            "budget": _budget(directory, charges),
        }

    descs = {k: node["descriptor"] for k, node in working.items()} | candidates
    references = [incumbent] if representation == "paired-program" else pool
    discovery_keys = [*references, selection["parent"], *candidates]
    discovery_rows = _measure(
        directory, "discovery", discovery_keys, descs, panels["discovery"], evaluate
    )
    if not all_valid(discovery_rows, incumbent):
        raise ValueError("Incumbent failed on this round's discovery panel")
    selected, discovery = discover(
        edits,
        candidates,
        discovery_rows,
        incumbent,
        active["discovery_rule"],
        allocation["confirmation_count"],
    )
    confirmation_keys = [
        *references,
        *(k for edit in selected for k in edit["versions"].values()),
    ]
    rows = {
        p: _measure(directory, p, confirmation_keys, descs, panels[p], evaluate)
        for p in ("a", "b")
    }
    if not all(all_valid(r, incumbent) for r in rows.values()):
        raise ValueError("Incumbent failed on a confirmation panel")
    rule = active["confirmation_rule"]
    require_matched = method != "pce-incumbent-only"
    quality, eligible, ranked, controls, failures = confirm_variants(
        rows, selected, references, incumbent, rule, require_matched=require_matched
    )
    lineup, nominations = nominate(eligible, controls, incumbent)
    promotion_rows = _measure(
        directory, "promotion", lineup, descs, panels["promotion"], evaluate
    )
    if not all_valid(promotion_rows, incumbent):
        raise ValueError("Incumbent failed on the promotion panel")
    promotion = promote(
        promotion_rows,
        nominations,
        incumbent,
        controls,
        require_matched=require_matched,
    )
    new_incumbent = promotion["winner"]
    members = _member_catalog(working, candidates, edits, generation)
    unavailable = {
        k
        for table in (discovery_rows, *rows.values(), promotion_rows)
        for k in table
        if not all_valid(table, k)
    }
    new_pool = _survive(
        representation, pool, ranked, eligible, new_incumbent, rows, unavailable
    )
    feedback = _feedback(
        slots,
        edits,
        discovery,
        quality,
        ranked,
        eligible,
        promotion,
        _reflection(representation, ranked, rows, members),
        new_pool,
    )
    budget = _budget(
        directory,
        charges,
        discovery_rows=discovery_rows,
        confirmation_rows=rows,
        promotion_rows=promotion_rows,
    )
    data = {
        "schema": SCHEMA,
        "status": "complete",
        "identity": identity,
        "method": method,
        "seed": identity["seed"],
        "generation": generation,
        "previous_record_hash": previous["record_hash"] if previous else None,
        "founder": cold,
        "parent": selection["parent"],
        "parent_selection": selection,
        "incumbent": new_incumbent,
        "pool": new_pool,
        "population": {k: members[k] for k in new_pool},
        "candidates": candidates,
        "slots": slots,
        "edits": edits,
        "diagnosis": diagnosis,
        "workflow": workflow,
        "allocation": allocation,
        "representation": representation,
        "discovery": {
            "scores": discovery,
            "shortlisted": [edit["slot"] for edit in selected],
        },
        "confirmation": {
            "scores": quality,
            "eligible": eligible,
            "ranked": ranked,
            "guard_controls": controls,
            "failures": failures,
            "rule": rule,
        },
        "promotion": promotion,
        "feedback": feedback,
        "budget": budget,
        "inner": charges,
    }
    return immutable(
        directory / "round.json", {**data, "record_hash": json_digest(data)}
    )


def _episode_count(rows):
    return sum(len(sequence) for sequence in rows.values())


def _budget(
    directory,
    charges,
    *,
    discovery_rows=None,
    confirmation_rows=None,
    promotion_rows=None,
):
    official = [charge for charge in charges if charge["source"] == "official-deepseek"]
    transport = transport_totals(directory)
    budget = {
        "calls": max(len(official), transport["logical_requests_dispatched"]),
        "output_tokens": sum(a["output_tokens"] for a in official),
        "candidate_episodes": _episode_count(discovery_rows or {})
        + sum(_episode_count(rows) for rows in (confirmation_rows or {}).values()),
        "promotion_episodes": _episode_count(promotion_rows or {}),
        "fixture_requests": len(charges) - len(official),
        "transport": transport,
    }
    if any(budget[key] > bound for key, bound in LIMIT.items()):
        raise ValueError("Evolution budgets exceeded")
    return budget


def _run(root, registry, method, seed, generation, evaluate, *, live, replay):
    root = Path(root)
    directory = round_dir(root, method, seed, generation)
    profile = registry["profile"]
    if (
        profile not in ("formal", "smoke", PCE_PROFILE)
        or method not in (PCE_ARMS if profile == PCE_PROFILE else GENERATIVE)
        or seed not in registry["seeds"]
        or generation > registry["rounds"]
        or registry.get("budgets", LIMIT) != LIMIT
    ):
        raise ValueError("Round lies outside the registered formal evolution protocol")
    scope_path = root / "evolution-scope.json"
    if replay:
        execution = read_json(scope_path)["execution"]
    else:
        execution = (
            "diagnostic-fixture" if profile == "smoke" and not live else "official"
        )
    if execution not in ("official", "diagnostic-fixture") or (
        execution == "diagnostic-fixture" and profile != "smoke"
    ):
        raise ValueError("Incompatible profile and evolution execution mode")
    panels = _panels(registry, seed, generation)
    metadata = {
        "study": registry.get("study", STUDY + "-" + profile),
        "profile": profile,
        "execution": execution,
    }
    immutable(scope_path, metadata)
    scope = {**metadata, "method": method, "seed": seed}
    identity = {**scope, "generation": generation, "panel_hash": json_digest(panels)}
    immutable(directory.parent / "scope.json", scope)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".train.lock"), timeout=55):
        finished = directory / "round.json"
        if finished.exists():
            record = _record(finished)
            if record["identity"] != identity:
                raise ValueError(
                    "Completed round has a different case or scope commitment"
                )
            if not replay:
                return record
        elif replay:
            raise FileNotFoundError(f"Missing completed round: {finished}")
        history = _history(root, method, seed, generation - 1)
        if any({k: r["identity"][k] for k in scope} != scope for r in history):
            raise ValueError(
                "Evolution history crosses method, seed or execution boundaries"
            )
        return _complete(directory, identity, history, panels, evaluate, live=live)


def train_one(root, registry, method, seed, generation, evaluate, *, live=True):
    """Advance one isolated round, or return what input or service it is awaiting."""
    return _run(
        root, registry, method, seed, generation, evaluate, live=live, replay=False
    )


def replay_round(root, registry, method, seed, generation):
    """Recompile and reselect a completed round from sealed replies and witnesses."""

    def unavailable(*_):
        raise FileNotFoundError("Missing sealed development episode rows for replay")

    result = _run(
        root, registry, method, seed, generation, unavailable, live=False, replay=True
    )
    if result["status"] != "complete":
        raise ValueError(f"Archived round cannot be replayed: {result['status']}")
    return result
