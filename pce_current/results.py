"""Build the sole active comparison from immutable schedules without new simulation."""

from pathlib import Path
from statistics import fmean

import numpy as np

from pce2.analysis import measures, write_csv
from pce2.engine import require
from pce2.panels import CONTROLS, ENDPOINTS, R1, REPS, SOURCE, mask
from pce2.study import OFF, collect, extras
from pce_current.policy import DEPLOYMENT, METHOD, load_policy
from pce_current.supplement import selected_episodes, selected_profiles
from rhca.config import ROOT
from rhca.study import evaluation, statistics
from rhca.util import file_hash, immutable, json_digest, read_json, seed_for

SOURCE_HOME = ROOT / "runs" / "rhca-adaptive-r2-ad7c8321"
ARCHIVE_HOME = ROOT / "runs" / "pce-no-replacement-ad7c8321"
OUTPUT = ROOT / "runs" / (METHOD + "-ad7c8321")


def audited_actions(home, accepted, proof, groups, counts):
    """Reuse only the six control audits. Main counts come from the selected witnesses."""
    audit = read_json(home / "fairness/audit.json")
    rows = [r for r in audit["counts"] if r["method"] in CONTROLS]
    require(
        counts["deferred"] == sum(sum(r["deferred"]) for r in groups[METHOD]) == 0
        and counts["worker"] == counts["robot"] == counts["detachments"] == 0
        and not any(any(r["replacements"]) for r in groups[METHOD]),
        "Forbidden action in the main method",
    )
    rows.append(
        {
            "method": METHOD,
            "designs": len(groups[METHOD]),
            "episodes": counts["episodes"],
            "reconfigurations": counts["reconfigurations"],
            "detachments": counts["detachments"],
            "worker_replacements": counts["worker"],
            "robot_replacements": counts["robot"],
            "explicit_replacements": counts["detachments"],
            "episodes_with_replacement": 0,
            "deferred_choices": counts["deferred"],
        }
    )
    require(
        audit["archive"] == accepted["archive_sha256"]
        and audit["formal"] == json_digest(proof)
        and len(rows) == len(groups)
        and {r["method"] for r in rows} == set(groups) == {METHOD, *CONTROLS},
        "Different trajectory audit",
    )
    for row in rows:
        designs = groups[row["method"]]
        require(
            row["episodes"] == len(proof["cases"]) * len(designs)
            and row["designs"] == len(designs)
            and row["worker_replacements"] == row["robot_replacements"] == 0
            and row["detachments"]
            == row["episodes_with_replacement"]
            == row["explicit_replacements"]
            == 0
            and row["deferred_choices"] in (None, 0),
            "Incomplete evidence or forbidden action detected",
        )
    return rows


def group_results(data, cols):
    matrix = measures(data, cols)
    scores = {key: statistics.summary(vals) for key, vals in matrix.items()}
    ranking = sorted(scores, key=lambda m: scores[m]["mean"])
    best = next(m for m in ranking if m != METHOD)
    target = scores[best]["mean"]
    wins = int(sum(matrix[METHOD].mean(axis=1) < target))
    return {
        "cases": len(cols),
        "scores": scores,
        "ranking": ranking,
        "best": best,
        "rank": 1 + sum(v["mean"] < scores[METHOD]["mean"] for v in scores.values()),
        "wins": wins,
        "reduction": 1 - scores[METHOD]["mean"] / target if target else None,
    }


def panels(data, cases):
    require(set(data) == {METHOD, *CONTROLS}, "Incorrect active comparison cohort")
    require(
        all(len(data[m]) == n for m, n in CONTROLS.items())
        and all(
            len(row["z"]) == len(cases) and np.isfinite(row["z"]).all()
            for designs in data.values()
            for row in designs
        ),
        "Incomplete comparison",
    )
    return {
        name: group_results(data, mask(cases, name))
        for name in (*ENDPOINTS, "unseen", "tight")
    }


def pilot_gate(scores):
    """Apply the original numerical criteria to the newly designated strategy."""
    decisions = {}
    for endpoint in ENDPOINTS:
        row = scores[endpoint]
        main = row["scores"][METHOD]
        require(main["runs"] == REPS["pilot"], "Expected five pilot designs")
        decisions[endpoint] = (
            main["mean"] < row["scores"][row["best"]]["mean"] and row["wins"] >= 3
        )
    return {
        "retrospective": True,
        "criteria": decisions,
        "passed": all(decisions.values()),
    }


def comparisons(data, cases):
    rows = []
    for name in ENDPOINTS:
        cols = mask(cases, name)
        x = measures(data, cols)
        strata = statistics.strata_of([cases[i] for i in cols])
        for method in CONTROLS:
            t = statistics.contrast(
                x[METHOD],
                x[method],
                strata,
                samples=20000,
                seed=seed_for(f"r2-sensitivity/{name}/{method}"),
            )
            rows.append({"endpoint": name, "method": METHOD, "control": method, **t})
    for row, p in zip(rows, statistics.holm([r["p_value"] for r in rows]), strict=True):
        row["holm_p"] = p
        row["family_size"] = len(rows)
        row["exploratory"] = True
    return rows


def historical(name, specs):
    """The 17 original automatic methods and R1, excluding rule-only solvers."""
    archive = ROOT / "runs" / SOURCE
    base = archive / "collected/runs/confirmatory"
    r1 = ROOT / "runs" / R1
    require(
        read_json(archive / "COMPLETE.json")["verified_download"]
        and read_json(base / "analysis/verification.json")["verified"]
        and read_json(r1 / "COMPLETE.json")["verified"],
        "Unverified historical archive",
    )
    table = read_json(base / "evaluation" / (name + ".json"))
    require(
        table["panel_sha256"] == json_digest(specs)
        and table["cases"] == [evaluation.case_info(s) for s in specs],
        "Different historical cases",
    )
    groups = {}
    for entry in table["runs"]:
        m = entry["method"]
        i = entry["index"]
        result = read_json(base / "design" / m / f"run-{i:02d}" / "result.json")
        require(
            entry["solver"] == json_digest({"program": result["program"]})
            and result["seed"] == entry["seed"]
            and result["method"] == m
            and result["program_id"] == entry["program_id"]
            and result["status"] == "complete",
            "Historical solver mismatch",
        )
        group = groups.setdefault(m, [])
        require(i == len(group), "Unexpected design sequence")
        group.append(table["solvers"][entry["solver"]])
    require(
        len(groups) == 17 and len(table["runs"]) == 140, "Historical cohort changed"
    )
    groups["pce-revised"] = []
    for i, digest in enumerate(read_json(r1 / "formal-verified.json")[name]):
        t = read_json(r1 / "formal" / f"run-{i:02d}" / (name + ".json"))
        require(
            json_digest(t) == digest
            and t["panel_sha256"] == table["panel_sha256"]
            and t["cases"] == table["cases"]
            and t["runs"][0]["method"] == "pce-revised",
            "R1 table",
        )
        groups["pce-revised"].append(t["solvers"][t["runs"][0]["solver"]])
    require(
        len(groups["pce-revised"]) == 10
        and all(
            not t["failed"] and len(t["z"]) == len(specs) and np.isfinite(t["z"]).all()
            for rows in groups.values()
            for t in rows
        ),
        "Missing historical outcomes",
    )
    return groups


def case_means(groups, cases):
    return [
        {**spec, **{m: fmean(v["z"][i] for v in g) for m, g in groups.items()}}
        for i, spec in enumerate(cases)
    ]


def exports(output, phase, groups, cases, scores, profiles):
    write_csv(
        output / f"{phase}-ranking.csv",
        [
            {
                "panel": key,
                "cases": block["cases"],
                "rank": pos,
                "method": m,
                **block["scores"][m],
            }
            for key, block in scores.items()
            for pos, m in enumerate(block["ranking"], 1)
        ],
    )
    write_csv(output / f"{phase}-cases.csv", case_means(groups, cases))
    write_csv(
        output / f"{phase}-designs.csv",
        [
            {
                "index": i,
                "method": METHOD,
                "solver": row["solver"],
                "source": row["source"],
                "seed": profile["seed"],
                **profile["policy"]["r2"],
                "replacements": sum(row["replacements"]),
                "deferred": sum(row["deferred"]),
                **{k: fmean(row["z"][j] for j in mask(cases, k)) for k in ENDPOINTS},
            }
            for i, (row, profile) in enumerate(
                zip(groups[METHOD], profiles, strict=True)
            )
        ],
    )


def check_previous(scores, previous):
    """Require exact agreement with the earlier all-waiting-disabled readout."""
    require(scores.keys() == previous.keys(), "Panel list changed")
    for key, block in scores.items():
        recorded = previous[key]
        expected = dict(recorded["scores"])
        expected[METHOD] = expected.pop(OFF)
        require(
            block["scores"] == expected
            and block["cases"] == recorded["cases"]
            and block["rank"] == recorded["rank"]
            and block["best"] == recorded["best"],
            f"Different archived results for {key}",
        )


def summarize(home=SOURCE_HOME, output=OUTPUT, archive=ARCHIVE_HOME, *, publish=None):
    output = Path(output)
    require(
        output.resolve() not in (home.resolve(), archive.resolve()), "Reserved archive"
    )
    accepted = read_json(home / "COMPLETE-AUDIT.json")
    previous = read_json(archive / "analysis.json")
    require(accepted["batch"] == home.name and accepted["verified"], "Missing audit")
    profiles, proofs, reference, original = {}, {}, {}, {}
    for phase in REPS:
        tables, proof = collect(home, phase)
        require(
            json_digest(proof)
            == read_json(home / f"{phase}-analysis.json")["proof"]
            == previous["sources"][phase],
            "Source changed",
        )
        proofs[phase] = proof
        reference[phase] = {m: tables[phase][m] for m in CONTROLS}
        original[phase] = tables[phase][OFF]
        profiles[phase] = selected_profiles(home, phase)
    selected, counts = selected_episodes(home, archive, accepted, profiles, original)
    groups = {p: reference[p] | {METHOD: selected[p]} for p in REPS}
    scores = {p: panels(groups[p], proofs[p]["cases"]) for p in REPS}
    actions = audited_actions(
        home, accepted, proofs["formal"], groups["formal"], counts["formal"]
    )
    tests = comparisons(groups["formal"], proofs["formal"]["cases"])
    history, designs = [], []
    sources = {p: json_digest(proofs[p]) for p in REPS}
    for panel, specs in extras("formal").items():
        key = "old-" + panel
        fixed = historical(panel, specs)
        sources[key] = json_digest(fixed)
        require(
            sources[key] == previous["sources"][key], "Different historical controls"
        )
        pool = fixed | {METHOD: selected[panel]}
        history.extend(
            case_means(pool, [{"panel": key, **evaluation.case_info(s)} for s in specs])
        )
        for i, row in enumerate(selected[panel]):
            require(row["solver"] == selected["formal"][i]["solver"], "Solver mismatch")
            designs.append(
                {
                    "panel": key,
                    "index": i,
                    "method": METHOD,
                    "solver": row["solver"],
                    "cases": len(specs),
                    "mean": fmean(row["z"]),
                    "replacements": sum(row["replacements"]),
                    "deferred": sum(row["deferred"]),
                }
            )
        scores["formal"][key] = group_results(pool, list(range(len(specs))))
    check_previous(scores["pilot"], previous["pilot"])
    check_previous(scores["formal"], previous["no_wait_sensitivity"])
    deploy = read_json(DEPLOYMENT)
    idx = read_json(home / "deployment.json")["index"]
    require(
        load_policy(DEPLOYMENT) == profiles["formal"][idx]["policy"]["r2"]
        and deploy["source_batch"] == home.name
        and deploy["index"] == idx
        and deploy["policy"] == profiles["formal"][idx]["policy"]
        and deploy["solver"] == selected["formal"][idx]["solver"],
        "Deployment mismatch",
    )
    sources["deployment"] = file_hash(DEPLOYMENT)
    evidence = {
        "study": home.name,
        "supplement": archive.name,
        "study_tar_sha256": accepted["archive_sha256"],
        "control_audit_sha256": file_hash(home / "fairness/audit.json"),
        "supplement_tar_sha256": previous["supplement"]["sha256"],
        "supplement_plan_sha256": file_hash(archive / "supplement-plan.json"),
        "prior_analysis_sha256": file_hash(archive / "analysis.json"),
        "selected_trajectories": counts,
    }
    summary = {
        "method": METHOD,
        "scope": "retrospective",
        "source": home.name,
        "new_model_calls": 0,
        "new_control_episodes": 0,
        "new_simulations": 0,
        "sources": sources,
        "evidence": evidence,
        "gate": pilot_gate(scores["pilot"]),
        "comparisons": tests,
        **scores,
    }
    immutable(output / "analysis.json", summary)
    immutable(output / "evidence.json", evidence)
    immutable(output / "deployment.json", deploy)
    for phase in REPS:
        immutable(output / (phase + "-policies.json"), profiles[phase])
        exports(
            output,
            phase,
            groups[phase],
            proofs[phase]["cases"],
            scores[phase],
            profiles[phase],
        )
    write_csv(output / "formal-actions.csv", actions)
    write_csv(output / "formal-contrasts.csv", tests)
    write_csv(output / "historical-cases.csv", history)
    write_csv(output / "historical-designs.csv", designs)
    if publish is not None:
        publish(summary, selected, profiles, reference, home)
    return summary
