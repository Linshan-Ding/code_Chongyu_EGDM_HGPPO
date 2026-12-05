"""Request, submit and apply an auditable native-Codex workflow plan."""

import argparse
import json
import math
import operator
import random
from pathlib import Path

from agent.paper.storage import json_digest, read_json

from .protocol import GENERATIVE, PCE_ARMS, immutable, seed_for

OUTER_METHODS = ("always", "adaptive")
ALLOCATIONS = {  # slots are U/H edit pairs, confirmation always uses two panels
    "breadth": {"slots": 4, "confirm_pairs": 1},
    "replication": {"slots": 2, "confirm_pairs": 2},
    "intermediate": {"slots": 3, "confirm_pairs": 1},
}
TOKEN_SPLITS = {
    "balanced": {"diagnosis": 2200, "design": 7800, "repair": 7800},
    "design": {"diagnosis": 1800, "design": 10000, "repair": 6000},
    "diagnosis": {"diagnosis": 3800, "design": 7400, "repair": 6600},
    "repair": {"diagnosis": 1800, "design": 6000, "repair": 10000},
}
SPACE = {
    "parent_rule": ("incumbent", "recent-best", "newest", "seeded-pool"),
    "donor_rule": ("recent-best", "newest", "cold", "seeded-pool"),
    "variation": ("mixed", "structural", "parameters", "recombination"),
    "discovery_rule": ("mean", "worst-case", "wins-first"),
    "confirmation_rule": ("pooled", "both-panels", "panel-a-first"),
    "allocation": tuple(ALLOCATIONS),
    "token_split": tuple(TOKEN_SPLITS),
}
DEFAULT_WORKFLOW = {field: values[0] for field, values in SPACE.items()}
OPERATORS = {
    "lt": operator.lt,
    "le": operator.le,
    "eq": operator.eq,
    "ge": operator.ge,
    "gt": operator.gt,
}
METRICS = {
    "round": "Current round number, starting at one.",
    "completed_rounds": "Number of preceding completed rounds in this seed and method.",
    "population_size": "Number of retained programs available for parent selection.",
    "promotion_streak_without_change": "Trailing rounds that kept the incumbent.",
    "last_compile_rate": "Fraction of requested edits compiled in the previous round.",
    "last_eligible": "Number of programs cleared by the previous two confirmation panels.",
    "last_panel_disagreement": "Fraction of compared programs with opposing A/B delta signs.",
    "last_trace_match": "Fraction of valid discovery candidates matching every incumbent trace.",
    "last_promotion_delta_minutes": "Previous deployed minus previous incumbent mean minutes on the same promotion panel.",
}
MAX_EDITS = 8
NATIVE = {"model": "gpt-6.2-sol", "reasoning_effort": "max", "access": "ChatGPT plan"}
FIXTURE = {"model": "independent-engineering-fixture", "access": "diagnostic-only"}


def round_dir(root, method, seed, generation):
    if (
        method not in (*GENERATIVE, *PCE_ARMS)
        or type(seed) is not int
        or seed < 0
        or type(generation) is not int
        or generation < 1
    ):
        raise ValueError("Invalid evolution method, seed or round")
    return Path(root) / "variants" / method / f"seed-{seed}" / f"r{generation:02d}"


def write_request(directory, identity, workflow, metrics, evidence):
    method = identity["method"]
    if method not in OUTER_METHODS or set(metrics) != set(METRICS):
        raise ValueError("Invalid outer workflow request")
    payload = {
        "identity": identity,
        "role": NATIVE,
        "instruction": (
            "Design the next offline evolution workflow for this method and seed only. "
            "Use only the supplied development evidence. Each comparison is paired on identical "
            "cases and uses unweighted mean tardiness in minutes. Choose the parent selection, "
            "variation, screening and budget settings that the evidence supports. Supply a short "
            "testable hypothesis and ordered edits to the base workflow. "
            + (
                "This method applies every edit in sequence."
                if method == "always"
                else "This method applies each edit in sequence only when its predicate is true."
            )
        ),
        "base_workflow": workflow,
        "metrics": metrics,
        "development": evidence,
        "edit_space": {k: list(v) for k, v in SPACE.items()},
        "meaning": {
            "parent_rule": "Incumbent, best in newest comparable confirmation, newest entrant, or seeded population draw.",
            "donor_rule": "Distinct donor selected from this seed's population or the public cold program.",
            "variation": "Slot mix of local, crossover, rewrite, transfer or numeric parameter edits.",
            "discovery_rule": "Rank edit pairs by best variant mean delta, worst single-case delta, or paired win count.",
            "confirmation_rule": "Pooled A+B improvement, improvement in both panels, or pooled improvement ranked by A then B.",
            "allocation": ALLOCATIONS,
            "token_split": TOKEN_SPLITS,
            "predicates": METRICS,
        },
        "submission_contract": {
            "request_hash": "Copy request_hash from this request.",
            "provenance": {
                **NATIVE,
                "agent_id": "ID of the native Codex agent that provided the plan",
            },
            "plan": {
                "hypothesis": "Nonempty text, at most 400 characters.",
                "edits": f"An ordered list of 1 to {MAX_EDITS} edit objects.",
                "edit_object": {
                    "field": "Key from edit_space",
                    "value": "Value for the field",
                    "when": {
                        "metric": "Key from metrics",
                        "op": list(OPERATORS),
                        "value": "Finite number",
                    },
                },
            },
        },
    }
    return immutable(
        directory / "outer-request.json",
        {**payload, "request_hash": json_digest(payload)},
    )


def outer_request(root, method, seed, generation):
    """Return the sealed development-only request for a native Codex agent."""
    path = round_dir(root, method, seed, generation) / "outer-request.json"
    request = read_json(path)
    payload = {k: v for k, v in request.items() if k != "request_hash"}
    ident = request["identity"]
    if request["request_hash"] != json_digest(payload) or (
        ident["method"],
        ident["seed"],
        ident["generation"],
    ) != (method, seed, generation):
        raise ValueError("Outer request identity mismatch")
    return request


def _validate_plan(plan):
    if not isinstance(plan, dict) or set(plan) != {"hypothesis", "edits"}:
        raise ValueError("Expected an outer hypothesis and ordered edits")
    hypothesis, edits = plan["hypothesis"], plan["edits"]
    if (
        not isinstance(hypothesis, str)
        or not 1 <= len(hypothesis.strip()) <= 400
        or not isinstance(edits, list)
        or not 1 <= len(edits) <= MAX_EDITS
    ):
        raise ValueError("Invalid outer hypothesis or edit count")
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"field", "value", "when"}:
            raise ValueError("An outer edit requires field, value and when")
        field, value, predicate = edit["field"], edit["value"], edit["when"]
        if (
            not isinstance(field, str)
            or field not in SPACE
            or value not in SPACE[field]
        ):
            raise ValueError("Outer edit lies outside the registered workflow space")
        if not isinstance(predicate, dict) or set(predicate) != {
            "metric",
            "op",
            "value",
        }:
            raise ValueError("An edit predicate requires metric, op and value")
        metric, op, threshold = predicate["metric"], predicate["op"], predicate["value"]
        if (
            not isinstance(metric, str)
            or metric not in METRICS
            or not isinstance(op, str)
            or op not in OPERATORS
            or type(threshold) not in (int, float)
            or abs(threshold) > 1e12
            or not math.isfinite(threshold)
        ):
            raise ValueError("Invalid edit predicate")


def _validate_submission(request, submission):
    if (
        not isinstance(submission, dict)
        or set(submission) != {"request_hash", "provenance", "plan"}
        or submission["request_hash"] != request["request_hash"]
    ):
        raise ValueError("Submission does not match this outer request hash")
    origin = submission["provenance"]
    if request["identity"]["execution"] == "diagnostic-fixture":
        if origin != FIXTURE:
            raise ValueError(
                "Diagnostic smoke requires its labeled engineering fixture"
            )
    elif (
        not isinstance(origin, dict)
        or set(origin) != {*NATIVE, "agent_id"}
        or any(origin.get(k) != v for k, v in NATIVE.items())
        or not isinstance(origin["agent_id"], str)
        or not 1 <= len(origin["agent_id"].strip()) <= 200
    ):
        raise ValueError(
            "Formal outer plans require an attested native Codex agent on the ChatGPT plan"
        )
    _validate_plan(submission["plan"])


def submit_outer(root, method, seed, generation, submission):
    """Seal a supplied native-agent answer after validating its request and plan."""
    request = outer_request(root, method, seed, generation)
    _validate_submission(request, submission)
    return immutable(
        round_dir(root, method, seed, generation) / "outer-plan.json", submission
    )


def accepted_outer(directory, request):
    path = directory / "outer-plan.json"
    if not path.exists():
        return None
    submission = read_json(path)
    _validate_submission(request, submission)
    return submission


def diagnostic_fixture_outer(request):
    if (
        request["identity"]["profile"] != "smoke"
        or request["identity"]["execution"] != "diagnostic-fixture"
    ):
        raise ValueError("Engineering fixtures are confined to diagnostic smoke")
    return {
        "request_hash": request["request_hash"],
        "provenance": FIXTURE,
        "plan": {
            "hypothesis": "Exercise sequential application and a false predicate.",
            "edits": [
                {
                    "field": "confirmation_rule",
                    "value": "both-panels",
                    "when": {"metric": "round", "op": "ge", "value": 1},
                },
                {
                    "field": "confirmation_rule",
                    "value": "pooled",
                    "when": {"metric": "last_eligible", "op": "gt", "value": 0},
                },
            ],
        },
    }


def _apply(plan, base, metrics, adaptive):
    workflow = dict(base)
    audit = []
    for edit in plan["edits"]:
        field, value, predicate = edit["field"], edit["value"], edit["when"]
        observed = metrics[predicate["metric"]]
        matches = OPERATORS[predicate["op"]](observed, predicate["value"])
        before = workflow[field]
        applied = matches or not adaptive
        if applied:
            workflow[field] = value
        audit.append(
            {
                **edit,
                "observed": observed,
                "matched": matches,
                "applied": applied,
                "before": before,
                "after": workflow[field],
            }
        )
    return workflow, audit


def resolve_outer(submission, base, metrics, method):
    plan = submission["plan"]
    workflow, edits = _apply(plan, base, metrics, adaptive=method == "adaptive")
    return {
        "source": submission["provenance"],
        "request_hash": submission["request_hash"],
        "submission_hash": json_digest(submission),
        "hypothesis": plan["hypothesis"],
        "base": base,
        "active": workflow,
        "edits": edits,
    }


def randomized_workflow(identity, base, metrics):
    seed = seed_for(
        f"{identity['study']}/{identity['seed']}/{identity['generation']}/random-workflow"
    )
    rng = random.Random(seed)
    fields = rng.choices(list(SPACE), k=rng.randint(1, MAX_EDITS))
    edits = [
        {
            "field": k,
            "value": rng.choice(SPACE[k]),
            "when": {"metric": "round", "op": "ge", "value": 1},
        }
        for k in fields
    ]
    plan = {
        "hypothesis": "Seeded draw from the registered workflow fields and values.",
        "edits": edits,
    }
    active, audit = _apply(plan, base, metrics, adaptive=False)
    return {
        "source": "registered-randomization",
        "random_seed": seed,
        "base": base,
        "active": active,
        "hypothesis": plan["hypothesis"],
        "edits": audit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("request", "submit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("method", choices=OUTER_METHODS)
    parser.add_argument("seed", type=int)
    parser.add_argument("generation", type=int)
    parser.add_argument("answer", type=Path, nargs="?")
    args = parser.parse_args()
    scope = (args.root, args.method, args.seed, args.generation)
    if args.action == "request" and args.answer is None:
        result = outer_request(*scope)
    elif args.action == "submit" and args.answer is not None:
        result = submit_outer(*scope, read_json(args.answer))
    else:
        parser.error("Use an answer file only with submit")
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
