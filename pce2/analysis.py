"""Offline statistics for the two-stage R2 experiment."""

import argparse
import csv
from pathlib import Path
from statistics import fmean

import numpy as np

from pce2.engine import require
from pce2.panels import CONTROLS, ENDPOINTS, METHOD, R1, REPS, SOURCE, mask
from pce2.study import OFF, STATIC, collect, complete, extras, gate
from rhca.config import ROOT
from rhca.study import statistics as stats
from rhca.util import file_hash, immutable, json_digest, read_json, seed_for

LABELS = {
    METHOD: "R2",
    "pce-revised": "R1",
    "pce-random-cases": "PCE 随机选例",
    "random-edits": "随机编辑",
    "eoh": "EoH",
    "pce-single-agent": "PCE 单智能体",
    "gphh-10x": "GPHH-10×",
    OFF: "关闭接替",
    STATIC: "固定预测",
}
TITLES = {
    "main": "常规面板",
    "d4": "D4 双重冲击",
    "generalisation": "泛化面板",
    "unseen": "未见场景",
    "tight": "紧交期",
    "confirmatory": "原主测试",
    "tiny": "原微型集",
}


def write_csv(file, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measures(data, columns):
    return {
        m: np.asarray([r["z"] for r in rows], dtype=float)[:, columns]
        for m, rows in data.items()
    }


def difference(x, y, strata, seed):
    d = x - y
    ci = stats.bootstrap_difference(
        d, np.zeros((1, d.shape[1])), strata, seed=seed, samples=20000
    )
    means = d.mean(axis=1)
    return {
        **ci,
        "wins": int(sum(means < -1e-9)),
        "ties": int(sum(abs(means) <= 1e-9)),
        "losses": int(sum(means > 1e-9)),
        "by_run": means.tolist(),
    }


def result_table(data, cases, cols, seed, tests):
    labels = [cases[i] for i in cols]
    groups = measures(data, cols)
    strata = stats.strata_of(labels)
    primary = groups[METHOD]
    scores = {}
    for m, x in groups.items():
        records = data[m]
        order = [c["size"] for c in labels]
        scenarios = [c["scenario"] for c in labels]
        timing = fmean(
            r["decision_ms"][i] / r["events"][i] for r in records for i in cols
        )
        scores[m] = {
            **stats.summary(x),
            "ms_per_event": timing,
            "scale": stats.by_group(x, order),
            "scenario": stats.by_group(x, scenarios),
        }
    ranking = sorted(
        (k for k in groups if k not in (OFF, STATIC)), key=lambda k: scores[k]["mean"]
    )
    best = next(k for k in ranking if k != METHOD)
    out = {"scores": scores, "ranking": ranking, "best": best, "cases": len(cols)}
    if tests:
        comparisons = {
            m: stats.contrast(primary, groups[m], strata, samples=20000, seed=seed + i)
            for i, m in enumerate(CONTROLS)
        }
        out["comparisons"] = comparisons
        out["ablations"] = {
            m: difference(primary, groups[m], strata, seed + i + 100)
            for i, m in enumerate((OFF, STATIC))
        }
    return out


def old_panel(name, rows, specs):
    archived = read_json(
        ROOT
        / "runs"
        / SOURCE
        / "collected/runs/confirmatory/evaluation"
        / (name + ".json")
    )
    require(archived["panel_sha256"] == json_digest(specs), "Different old panel")
    data = {METHOD: rows[METHOD], "pce-revised": []}
    for row in archived["runs"]:
        data.setdefault(row["method"], []).append(archived["solvers"][row["solver"]])
    for idx in range(10):
        table = read_json(
            ROOT / "runs" / R1 / "formal" / f"run-{idx:02d}" / (name + ".json")
        )
        require(table["panel_sha256"] == archived["panel_sha256"], "Different R1 panel")
        data["pce-revised"].append(table["solvers"][table["runs"][0]["solver"]])
    return result_table(data, archived["cases"], list(range(len(specs))), 0, False)


def analysis(home, phase):
    accepted = read_json(home / (phase + "-local.json"))
    require(
        accepted["verified"]
        and file_hash(home / (phase + "-records.tar.gz")) == accepted["sha256"],
        "Incomplete local verification",
    )
    verdict = gate(home)
    if phase == "formal":
        require(
            verdict["passed"] and complete(home)["verified"],
            "Unverified formal results",
        )
    panels, proof = collect(home, phase)
    main = panels[phase]
    cases = proof["cases"]
    rows = []
    for i in range(REPS[phase]):
        folder = home / phase / f"run-{i:02d}"
        res = read_json(folder / "result.json")
        item = {
            "index": i,
            "seed": res["seed"],
            "solver": res["solver"],
            **res["usage"],
            "model_candidates": res["model_candidates"],
            "finalists": res["finalists"],
            "source": res["origin"]["source"],
            "objective": res["objective"],
            "replacement_count": sum(main[METHOD][i]["replacements"]),
            "moves": sum(main[METHOD][i]["moves"]),
            "pressure_events": sum(main[METHOD][i]["pressure_events"]),
        }
        for endpoint in ENDPOINTS:
            for m in (METHOD, OFF, STATIC):
                item[f"{endpoint}-{m}"] = fmean(
                    main[m][i]["z"][j] for j in mask(cases, endpoint)
                )
        rows.append(item | res["policy"]["r2"])
    write_csv(home / (phase + "-designs.csv"), rows)
    write_csv(
        home / (phase + "-cases.csv"),
        [
            {**c, **{m: fmean(r["z"][i] for r in rr) for m, rr in main.items()}}
            for i, c in enumerate(cases)
        ],
    )
    scores = {}
    for name in (*ENDPOINTS, "unseen", "tight"):
        cols = mask(cases, name)
        scores[name] = result_table(
            main, cases, cols, seed_for("pce2/" + phase + "/" + name), name in ENDPOINTS
        )
    comparisons = [
        v for name in ENDPOINTS for v in scores[name]["comparisons"].values()
    ]
    for c, p in zip(
        comparisons, stats.holm([c["p_value"] for c in comparisons]), strict=True
    ):
        c["holm_p"] = p
        c["family_size"] = len(comparisons)
        c["strong_win"] = p < 0.05 and c["ci95_high"] < 0
    for k, cs in extras(phase).items():
        scores["old-" + k] = old_panel(k, panels[k], cs)
    ranks = [
        {
            "panel": name,
            "cases": v["cases"],
            "rank": i,
            "method": m,
            **{k: x for k, x in v["scores"][m].items() if not isinstance(x, dict)},
        }
        for name, v in scores.items()
        for i, m in enumerate(v["ranking"], 1)
    ]
    write_csv(home / (phase + "-ranking.csv"), ranks)
    write_csv(
        home / (phase + "-contrasts.csv"),
        [
            {"panel": name, "control": m, **c}
            for name in ENDPOINTS
            for m, c in scores[name]["comparisons"].items()
        ],
    )
    if phase == "formal":
        idx = min(range(len(rows)), key=lambda i: rows[i]["objective"])
        selected = read_json(home / "formal" / f"run-{idx:02d}" / "result.json")
        immutable(
            home / "deployment.json",
            {
                "index": idx,
                "criterion": "minimum registered design objective",
                "solver": selected["solver"],
                "policy": selected["policy"],
            },
        )
    result = {
        "phase": phase,
        "gate": verdict["passed"],
        "scores": scores,
        "proof": json_digest(proof),
    }
    immutable(home / (phase + "-analysis.json"), result)
    for name, item in scores.items():
        best = item["best"]
        print(
            name,
            item["cases"],
            item["ranking"].index(METHOD) + 1,
            "/",
            len(item["ranking"]),
            round(item["scores"][METHOD]["mean"], 4),
            best,
            round(item["scores"][best]["mean"], 4),
        )
        if name in ENDPOINTS:
            comp = item["comparisons"][best]
            print(
                "delta, Holm, CI",
                *[
                    round(comp[k], 6)
                    for k in ("relative_difference", "holm_p", "ci95_low", "ci95_high")
                ],
            )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("home", type=Path)
    cli.add_argument("phase", choices=REPS)
    args = cli.parse_args()
    analysis(args.home, args.phase)
