"""Paired full-episode discovery, confirmation and independent promotion."""

from statistics import mean

from .protocol import EPS, LIMIT, PHASES


def all_valid(rows, key):
    return all("invalid" not in r for r in rows[key])


def paired_difference(rows, challenger, incumbent):
    result, base = rows[challenger], rows[incumbent]
    if [r["case"] for r in result] != [r["case"] for r in base]:
        raise ValueError("Comparisons require identical ordered case IDs")
    delta = [a["z"] - b["z"] for a, b in zip(result, base, strict=True)]
    matches = sum(a["trace"] == b["trace"] for a, b in zip(result, base, strict=True))
    return {
        "mean_minutes": mean(r["z"] for r in result),
        "baseline_minutes": mean(r["z"] for r in base),
        "delta_minutes": mean(delta),
        "maximum_case_delta_minutes": max(delta),
        "wins": sum(x < -EPS for x in delta),
        "matching_traces": matches,
        "cases": len(delta),
    }


def _discovery_rank(comparison, rule):
    delta = comparison["delta_minutes"]
    if rule == "worst-case":
        return comparison["maximum_case_delta_minutes"], delta
    if rule == "wins-first":
        return -comparison["wins"], delta
    return (delta,)


def discover(edits, candidates, rows, incumbent, rule, count):
    scores = {
        k: paired_difference(rows, k, incumbent)
        for k in candidates
        if all_valid(rows, k)
    }
    ranked = []
    for edit in edits:
        keys = list(edit["versions"].values())
        if keys and all(k in scores for k in keys):
            score = min(_discovery_rank(scores[k], rule) for k in keys)
            ranked.append((score, edit["slot"], edit))
    ranked.sort()
    return [edit for _, _, edit in ranked[:count]], scores


def compare_panels(rows, challenger, incumbent, rule):
    a, b = (paired_difference(rows[name], challenger, incumbent) for name in ("a", "b"))
    pooled = (a["cases"] * a["delta_minutes"] + b["cases"] * b["delta_minutes"]) / (
        a["cases"] + b["cases"]
    )
    eligible = (
        a["delta_minutes"] < -EPS and b["delta_minutes"] < -EPS
        if rule == "both-panels"
        else pooled < -EPS
    )
    return {
        "a": a,
        "b": b,
        "pooled_delta_minutes": pooled,
        "passes": eligible,
        "panel_disagreement": a["delta_minutes"] * b["delta_minutes"] < 0,
    }


def _confirmation_rank(summary, rule, key):
    score = summary["pooled_delta_minutes"]
    if rule == "panel-a-first":
        return summary["a"]["delta_minutes"], summary["b"]["delta_minutes"], score, key
    return score, key


def confirm_variants(
    rows, selected, references, incumbent, rule, *, require_matched=True
):
    def complete(key):
        return all(all_valid(rows[name], key) for name in ("a", "b"))

    quality, eligible, guard_control, failures = {}, set(), {}, {}
    for key in references:
        if complete(key):
            quality[key] = {
                "versus_incumbent": compare_panels(rows, key, incumbent, rule)
            }
            if quality[key]["versus_incumbent"]["passes"]:
                eligible.add(key)
        else:
            failures[key] = "Invalid confirmation episode"
    for edit in selected:
        variants = edit["versions"]
        if not all(complete(key) for key in variants.values()):
            failures.update(
                {
                    key: "Its edit did not complete every paired confirmation episode"
                    for key in variants.values()
                }
            )
            continue
        for version, key in variants.items():
            versus_incumbent = compare_panels(rows, key, incumbent, rule)
            result = {"versus_incumbent": versus_incumbent}
            if version == "h":
                u = variants["u"]
                guard_control[key] = u
                result["versus_u"] = compare_panels(rows, key, u, rule)
            if versus_incumbent["passes"] and (
                version != "h" or not require_matched or result["versus_u"]["passes"]
            ):
                eligible.add(key)
            quality[key] = result
    ranked = sorted(
        quality,
        key=lambda k: _confirmation_rank(quality[k]["versus_incumbent"], rule, k),
    )
    return (
        quality,
        [k for k in ranked if k in eligible],
        ranked,
        guard_control,
        failures,
    )


def nominate(eligible, guard_control, incumbent):
    lineup, nominated = [incumbent], []
    for key in eligible:
        matching = [key, guard_control[key]] if key in guard_control else [key]
        proposed = list(dict.fromkeys([*lineup, *matching]))
        if len(proposed) * PHASES["promotion"] <= LIMIT["promotion_episodes"]:
            lineup = proposed
            nominated.append(key)
    return lineup, nominated


def promote(rows, nominated, incumbent, guard_control, *, require_matched=True):
    scores, options = {}, []
    for key in nominated:
        if not all_valid(rows, key):
            scores[key] = {"passes": False, "reason": "Invalid promotion episode"}
            continue
        baseline = paired_difference(rows, key, incumbent)
        score = {
            "versus_incumbent": baseline,
            "passes": baseline["delta_minutes"] < -EPS,
        }
        if (u := guard_control.get(key)) is not None:
            if all_valid(rows, u):
                score["versus_u"] = paired_difference(rows, key, u)
                if require_matched:
                    score["passes"] &= score["versus_u"]["delta_minutes"] < -EPS
            else:
                score.update(
                    {
                        "passes": False,
                        "reason": "Unconditional control has an invalid promotion episode",
                    }
                )
        scores[key] = score
        if score["passes"]:
            options.append((baseline["mean_minutes"], key))
    winner = min(options)[1] if options else incumbent
    return {
        "tested": list(rows),
        "nominated": nominated,
        "scores": scores,
        "winner": winner,
        "previous_incumbent": incumbent,
        "changed": winner != incumbent,
        "delta_minutes": paired_difference(rows, winner, incumbent)["delta_minutes"],
        "mean_minutes": paired_difference(rows, winner, incumbent)["mean_minutes"],
    }
