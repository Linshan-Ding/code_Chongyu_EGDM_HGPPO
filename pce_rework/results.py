"""Verified method comparisons. All test panels are read only after design."""
import argparse
import csv
from pathlib import Path

import numpy as np

from pce_rework.panels import METHOD, OPPONENTS, REPEATS, SOURCE
from pce_rework.study import CONTROL, collect, directory, gate, matrices, require
from rhca.config import ROOT
from rhca.study import statistics as stats
from rhca.study.analysis import deployment
from rhca.util import immutable, json_digest, read_json, seed_for

LABELS = {METHOD: "重构 PCE", CONTROL: "同次设计的单策略", "pce": "原版 PCE", "evodr": "EvoDR",
          "pce-random-cases": "PCE 随机选例", "random-edits": "随机编辑", "eoh": "EoH"}
NAMES = {"pilot": "预实验", "holdout": "独立留出集", "confirmatory": "原主测试",
         "generalisation": "原泛化集", "tiny": "原微型集"}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def by_run(home, phase):
    rows, result_map = [], {}
    for index in range(REPEATS[phase]):
        folder = directory(home, phase, index)
        record = read_json(folder / "result.json")
        result_map[METHOD, index] = record
        trace = record["trajectory"]
        row = {"index": index, "seed": record["seed"], "calls": record["calls"],
               "output_tokens": record["tokens"]["output_tokens_charged"],
               "simulated_orders": record["ledger"]["simulated_orders"],
               "admissible_edits": record["valid_edits"], "candidates": record["candidates"],
               "invalid_candidates": record["invalid_candidates"], "tested_portfolios": record["tested_portfolios"],
               "leaves": record["complexity"]["leaves"], "single_origin": record["single_origin"],
               "single_id": record["single_program_id"], "program_id": record["program_id"],
               "validation": trace[-1]["validation_mean_tardiness"]}
        for name in (["pilot"] if phase == "pilot" else ["holdout", "confirmatory", "generalisation", "tiny"]):
            table = read_json(folder / (name + ".json"))
            for solver in table["runs"]:
                row[name + ("_single" if solver["method"] == CONTROL else "")] = float(
                    np.mean(table["solvers"][solver["solver"]]["z"]))
        rows.append(row)
    if phase == "formal":
        immutable(home / "deployment-program.json", deployment(result_map, METHOD))
    write_csv(home / (phase + "-designs.csv"), rows)
    return rows


def compare(home, name, tables):
    if name not in ("pilot", "holdout"):
        old = read_json(ROOT / "runs" / SOURCE / "collected/runs/confirmatory/evaluation" / (name + ".json"))
        require(old["panel_sha256"] == tables[0]["panel_sha256"] and old["cases"] == tables[0]["cases"],
                "Archived test cases differ")
        tables = [old] + tables
    cases = tables[0]["cases"]
    data = {k: np.asarray(v, dtype=float) for k, v in matrices(tables).items()}
    require(all(np.isfinite(v).all() for v in data.values()), "Missing outcomes")
    primary = data[METHOD]
    strata = stats.strata_of(cases)
    sample_seed = seed_for("paired-revision/" + name)
    summary = {}
    timing = {k: [] for k in data}
    for table in tables:
        for row in table["runs"]:
            solver = table["solvers"][row["solver"]]
            timing[row["method"]].extend(ms/n for ms, n in zip(solver["decision_ms"], solver["events"], strict=True))
    for method, matrix in data.items():
        summary[method] = stats.summary(matrix) | {
            "ms_per_event": float(np.mean(timing[method])),
            "sizes": stats.by_group(matrix, [c["size"] for c in cases]),
            "scenarios": stats.by_group(matrix, [c["scenario"] for c in cases]),
            "parts": stats.by_group(matrix, [c["part"] for c in cases])}
    ranking = sorted((m for m in summary if m != CONTROL), key=lambda m:summary[m]["mean"])
    stats_rows = []
    for index, method in enumerate(ranking, 1):
        info = summary[method]
        stats_rows.append({"rank": index, "method": method, **{k: v for k,v in info.items() if not isinstance(v, dict)},
                           **info["sizes"], **info["scenarios"]})
    write_csv(home / (name + "-ranking.csv"), stats_rows)
    case_rows = [{**case, **{m: float(data[m][:,i].mean()) for m in data}} for i,case in enumerate(cases)]
    write_csv(home / (name + "-cases.csv"), case_rows)
    rows = stats.family(primary, {m:data[m] for m in OPPONENTS}, strata, seed=sample_seed)
    out = {"cases": len(cases), "summary": summary, "ranking": ranking, "contrasts": rows}
    if CONTROL in data:
        for t in tables[1:]:
            a, b = t["runs"]
            require((a["method"],b["method"]) == (METHOD,CONTROL) and a["seed"] == b["seed"],
                    "Not a matched comparison")
        diff = primary - data[CONTROL]
        ci = stats.bootstrap_difference(diff, np.zeros((1, len(cases))), strata, seed=sample_seed)
        deltas = diff.mean(axis=1)
        ci.update({"by_design": deltas.tolist(), "wins": int((deltas < -1e-9).sum()),
                   "ties": int((np.abs(deltas)<=1e-9).sum()), "losses": int((deltas > 1e-9).sum()),
                   "by_size": stats.by_group(diff, [c["size"] for c in cases]),
                   "by_scenario": stats.by_group(diff, [c["scenario"] for c in cases])})
        out["matched_single"] = ci
    immutable(home / (name + "-comparison.json"), out)
    return out


def process(home, phase):
    approval = gate(home)
    acceptance = read_json(home / (phase + "-acceptance.json"))
    require(acceptance["verified"], "Unverified transfer")
    if phase == "formal":
        require(approval["passed"], "Not authorized by verified pilot")
    tables = collect(home, phase)
    if phase == "formal":
        require(read_json(home / "formal-verified.json") ==
                {k: [json_digest(t) for t in tbs] for k, tbs in tables.items()}, "Different scores")
    designs = by_run(home, phase)
    results = {k:compare(home, k, t) for k, t in tables.items()}
    if phase == "formal":
        sensitivity(home, tables["holdout"])
    print("phase", phase, "gate", approval["passed"], "leaves", [row["leaves"] for row in designs])
    for key, res in results.items():
        print(key, "rank", res["ranking"].index(METHOD)+1, "of", len(res["ranking"]),
              {m: round(res["summary"][m]["mean"], 5) for m in (METHOD, CONTROL, *OPPONENTS) if m in res["summary"]})
        if "matched_single" in res:
            print("paired delta", res["matched_single"]["difference"], "wins", res["matched_single"]["wins"])


def sensitivity(home, tables):
    """Retain the original interval and repeat with ten times the draws and a new seed."""
    data = {k:np.asarray(v) for k, v in matrices(tables).items()}
    strata = stats.strata_of(tables[0]["cases"])
    seed = seed_for("sensitivity/holdout")
    estimates = {}
    for i, method in enumerate((*OPPONENTS, CONTROL)):
        primary, other = data[METHOD], data[method]
        if method == CONTROL:
            primary, other = primary - other, np.zeros((1, primary.shape[1]))
        estimates[method] = stats.bootstrap_difference(primary, other, strata, samples=100000, seed=seed+i)
    return immutable(home / "holdout-sensitivity.json",
                     {"samples":100000, "seed":seed, "contrasts":estimates})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("home", type=Path)
    cli.add_argument("phase", choices=REPEATS)
    args = cli.parse_args()
    process(args.home, args.phase)
