#!/usr/bin/env python3
"""Derived tables of the FARS manuscript, computed from the released results only.

Run from the code repository root:

    python paper_assets/scripts/derive.py

Reads results/*.csv, results/study.json.gz and results/ablation/* (all public, produced by `python -m pce_current`
and `python -m pce_ablation`), and writes paper_assets/derived/*.csv and summary.json. Nothing is simulated and no
language model is called. make_tables.py turns these files into the tables and the result macros of the manuscript.
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, stdev

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
OUT = REPO / "paper_assets" / "derived"

FARS = "fars"
CONTROLS = ("pce-revised", "pce-random-cases", "eoh", "random-edits", "gphh-10x", "pce-single-agent")
NAMES = {
    FARS: "FARS",
    "pce-revised": "PCE-R",
    "pce-random-cases": "PCE-RC",
    "pce-single-agent": "PCE-SA",
    "eoh": "EoH",
    "random-edits": "Random edits",
    "gphh-10x": "GPHH-10$\\times$",
    "gphh": "GPHH",
    "pce": "PCE",
    "pce-u-only": "PCE-U",
    "pce-fixed": "PCE-F",
    "pce-score-only": "PCE-S",
    "pce-h-only": "PCE-H",
    "pce-population-1": "PCE-P1",
    "pce-population-3": "PCE-P3",
    "pce-high-effort": "PCE-HE",
    "reevo": "ReEvo",
    "evodr": "EvoDR",
    "sampling": "LLM sampling",
    "Starting program": "Starting program",
    "Urgent-ATC": "Urgent-ATC",
    "Periodic-ATC": "Periodic-ATC",
    "Fixed-ATC": "Fixed-ATC",
    "RH-ALNS": "RH-ALNS",
}
RULES = ("Urgent-ATC", "Periodic-ATC", "Fixed-ATC", "RH-ALNS", "Starting program")
SETS = ("main", "generalisation")
SUBSETS = ("unseen", "tight")
PARAMS = ("window", "forecast", "capacity", "flow", "buffer", "travel", "width", "urgency", "surge")
START = {"window": 5, "forecast": 2, "capacity": 0.4, "flow": 0.12, "buffer": 0.1, "travel": 0.08, "width": 10,
         "urgency": 2.0, "surge": 0.6}
BOUNDS = {"window": (3, 9), "forecast": (1, 4), "capacity": (0.05, 3.0), "flow": (0.01, 0.5), "buffer": (0.0, 0.35),
          "travel": (0.0, 0.4), "width": (6, 14), "urgency": (0.8, 4.0), "surge": (0.1, 1.5)}


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_json(name: str, data, end: str = "\n") -> None:
    """JSON with LF line ends on every platform, so that a run on Windows leaves the files unchanged."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=1, default=str) + end, encoding="utf-8", newline="\n")


def require(ok: bool, message: str) -> None:
    if not ok:
        sys.exit(f"derive.py: {message}")


def member(case: dict, endpoint: str) -> bool:
    """Endpoint membership of a formal case (pce2/panels.py:mask)."""
    part = case["part"]
    if endpoint == "main":
        return part == "main"
    if endpoint == "generalisation":
        return part in ("tight", "unseen")
    return part == endpoint


study = json.load(gzip.open(RES / "study.json.gz"))
formal = study["panels"]["formal"]
cases = formal["cases"]
require(len(cases) == 192 and len({c["instance_id"] for c in cases}) == 192, "formal panel must have 192 distinct cases")


def per_method(panel: dict, field: str) -> dict[str, list[list[float]]]:
    """For every method the per-design lists of a solver field, in design order."""
    out = defaultdict(list)
    for run in sorted(panel["runs"], key=lambda r: (r["method"], r["index"])):
        block = panel["solvers"][run["solver"]]
        require(not block.get("failed"), f"failed assessment in {run['method']}")
        out[run["method"]].append([float(v) for v in block[field]])
    return out


z = per_method(formal, "z")
tardy = per_method(formal, "tardy")
decision = per_method(formal, "decision_ms")
p95 = per_method(formal, "p95_ms")
events = per_method(formal, "events")
require(len(z[FARS]) == 10 and all(len(z[m]) in (5, 10) for m in CONTROLS), "design counts")

# ---- 1. ranking on the formal sets and subsets (checked against the released ranking) -------------------------
released = {(r["panel"], r["method"]): r for r in read_csv(RES / "formal-ranking.csv")}
rank_rows = []
for endpoint in SETS + SUBSETS:
    idx = [i for i, c in enumerate(cases) if member(c, endpoint)]
    stats = {}
    for m in (FARS, *CONTROLS):
        design_means = [fmean(d[i] for i in idx) for d in z[m]]
        stats[m] = (fmean(design_means), stdev(design_means), median(design_means), min(design_means),
                    max(design_means), len(design_means))
    order = sorted(stats, key=lambda m: stats[m][0])
    for m in order:
        mean, sd, med, best, worst, n = stats[m]
        rel = released[(endpoint, m)]
        require(abs(float(rel["mean"]) - mean) < 1e-9 and int(rel["cases"]) == len(idx), f"ranking {endpoint} {m}")
        rank_rows.append({"panel": endpoint, "cases": len(idx), "method": m, "name": NAMES[m], "designs": n,
                          "mean": mean, "sd": sd, "median": med, "best": best, "worst": worst,
                          "rank": order.index(m) + 1})
write_csv("ranking.csv", rank_rows)
rank = {(r["panel"], r["method"]): r for r in rank_rows}

# ---- 2. pairwise contrasts (released; checked for the family and the means) ----------------------------------
contrasts = read_csv(RES / "formal-contrasts.csv")
require(len(contrasts) == 12 and {r["family_size"] for r in contrasts} == {"12"}, "12 contrasts")
con_rows = []
for r in contrasts:
    require(r["method"] == FARS and r["control"] in CONTROLS, "contrast methods")
    require(abs(float(r["mean_a"]) - rank[(r["endpoint"], FARS)]["mean"]) < 1e-9, "contrast mean")
    con_rows.append({"set": r["endpoint"], "control": r["control"], "name": NAMES[r["control"]],
                     "runs_fars": int(r["runs_a"]), "runs_control": int(r["runs_b"]),
                     "fars": float(r["mean_a"]), "control_mean": float(r["mean_b"]),
                     "difference": float(r["difference"]), "relative": float(r["relative_difference"]),
                     "low": float(r["ci95_low"]), "high": float(r["ci95_high"]), "p": float(r["p_value"]),
                     "holm": float(r["holm_p"]), "a12": float(r["a12"]), "better": int(r["cases_better"]),
                     "tied": int(r["cases_equal"]), "worse": int(r["cases_worse"])})
write_csv("contrasts.csv", con_rows)

# ---- 3. per-case differences (design-averaged case values), for Fig. 3 ---------------------------------------
case_rows = read_csv(RES / "formal-cases.csv")
require(len(case_rows) == 192, "formal-cases rows")
by_id = {c["instance_id"]: c for c in cases}
diff_rows = []
for endpoint in SETS:
    for c in case_rows:
        if not member(by_id[c["instance_id"]], endpoint):
            continue
        for m in CONTROLS:
            diff_rows.append({"set": endpoint, "control": m, "instance_id": c["instance_id"], "size": c["size"],
                              "difference": float(c[FARS]) - float(c[m])})
write_csv("case-differences.csv", diff_rows)
for r in con_rows:  # the released case counts are the signs of these differences
    d = [x["difference"] for x in diff_rows if x["set"] == r["set"] and x["control"] == r["control"]]
    require((sum(v < 0 for v in d), sum(v > 0 for v in d)) == (r["better"], r["worse"]), "case wins")

# ---- 4. factor levels on the main set, tardy shares and reconfigurations ------------------------------------
main_idx = [i for i, c in enumerate(cases) if member(c, "main")]
levels = [("size", v) for v in ("S", "M", "L")] + [("scenario", v) for v in ("D1", "D3")] + \
         [("load", v) for v in (0.9, 1.2)] + [("relocation", v) for v in (0.5, 2.0)]
factor_rows = []
for m in (FARS, *CONTROLS):
    for factor, level in levels:
        idx = [i for i in main_idx if cases[i][factor] == level]
        factor_rows.append({"method": m, "name": NAMES[m], "factor": factor, "level": level, "cases": len(idx),
                            "mean": fmean(fmean(d[i] for i in idx) for d in z[m])})
write_csv("factors.csv", factor_rows)

actions = {r["method"]: r for r in read_csv(RES / "formal-actions.csv")}
behavior_rows = []
for m in (FARS, *CONTROLS):
    a = actions[m]
    require(int(a["episodes"]) == 192 * len(z[m]), "episodes in the action audit")
    require(all(int(a[k]) == 0 for k in ("detachments", "worker_replacements", "robot_replacements",
                                          "explicit_replacements", "episodes_with_replacement")), "replacements")
    behavior_rows.append({
        "method": m, "name": NAMES[m], "designs": len(z[m]), "episodes": int(a["episodes"]),
        "reconfigurations": int(a["reconfigurations"]),
        "per_episode": int(a["reconfigurations"]) / int(a["episodes"]),
        "deferred": a["deferred_choices"],
        "tardy_main": fmean(fmean(d[i] for i in main_idx) for d in tardy[m]),
        "tardy_all": fmean(fmean(d) for d in tardy[m]),
        "events_main": fmean(fmean(d[i] for i in main_idx) for d in events[m]),
    })
write_csv("behavior.csv", behavior_rows)

# ---- 5. decision time per episode and the 95th percentile per event ------------------------------------------
dec_rows = []
for m in (FARS, *CONTROLS):
    for size in ("S", "M", "L"):
        idx = [i for i, c in enumerate(cases) if c["size"] == size]
        dec_rows.append({"method": m, "name": NAMES[m], "size": size, "cases": len(idx),
                         "seconds": fmean(fmean(d[i] for i in idx) for d in decision[m]) / 1000.0,
                         "p95_ms": fmean(fmean(d[i] for i in idx) for d in p95[m])})
write_csv("decision.csv", dec_rows)

# ---- 6. design cost per run ---------------------------------------------------------------------------------
usage = {u["method"]: u for u in study["original_analysis"]["usage"]}
cost_rows = []
f = study["design_usage"]["formal"]
require(len(f) == 10 and all(x["calls"] == 9 for x in f), "FARS formal usage: nine calls in each of ten runs")
cost_rows.append({"method": FARS, "name": NAMES[FARS], "runs": len(f), "calls": fmean(x["calls"] for x in f),
                  "tokens": fmean(x["output_tokens"] for x in f), "orders": fmean(x["simulated_orders"] for x in f),
                  "tokens_min": min(x["output_tokens"] for x in f), "tokens_max": max(x["output_tokens"] for x in f),
                  "orders_min": min(x["simulated_orders"] for x in f),
                  "orders_max": max(x["simulated_orders"] for x in f)})
r1 = study["r1_designs"]
require(len(r1) == 10, "ten R1 designs")
cost_rows.append({"method": "pce-revised", "name": NAMES["pce-revised"], "runs": 10,
                  "calls": fmean(x["calls"] for x in r1),
                  "tokens": fmean(x["tokens"]["output_tokens_charged"] for x in r1),
                  "orders": fmean(x["ledger"]["simulated_orders"] for x in r1),
                  "tokens_min": min(x["tokens"]["output_tokens_charged"] for x in r1),
                  "tokens_max": max(x["tokens"]["output_tokens_charged"] for x in r1),
                  "orders_min": min(x["ledger"]["simulated_orders"] for x in r1),
                  "orders_max": max(x["ledger"]["simulated_orders"] for x in r1)})
for m in CONTROLS[1:]:
    u = usage[m]
    cost_rows.append({"method": m, "name": NAMES[m], "runs": u["runs"], "calls": u["calls"],
                      "tokens": u["output_tokens_charged"], "orders": u["simulated_orders"],
                      "tokens_min": "", "tokens_max": "", "orders_min": "", "orders_max": ""})
write_csv("costs.csv", cost_rows)
pilot_usage = study["design_usage"]["pilot"]
all_usage = [{"method": m, "name": NAMES.get(m, m), "runs": u["runs"], "calls": u["calls"],
              "tokens": u["output_tokens_charged"], "orders": u["simulated_orders"],
              "stopped": "; ".join(f"{k} {v}" for k, v in u["stopped"].items())}
             for m, u in usage.items()]
write_csv("costs-all.csv", all_usage)

# ---- 7. ablation (released) ----------------------------------------------------------------------------------
summary_ab = {(r["panel"], r["arm"]): r for r in read_csv(RES / "ablation" / "summary.csv")}
contr_ab = {(r["panel"], r["arm"]): r for r in read_csv(RES / "ablation" / "contrasts.csv")}
ab_rows = []
for (panel, arm), r in summary_ab.items():
    c = contr_ab.get((panel, arm), {})
    ab_rows.append({"panel": panel, "arm": arm, "designs": int(r["designs"]), "cases": int(r["cases"]),
                    "mean": float(r["mean"]), "sd": float(r["sd"]), "change": float(r["change"]),
                    "percent": float(r["percent"]), "low": c.get("low", ""), "high": c.get("high", ""),
                    "worse": c.get("worse", ""), "better": c.get("better", ""), "p": c.get("p", ""),
                    "holm": c.get("holm_p", "")})
write_csv("ablation.csv", ab_rows)
for endpoint in SETS:
    require(abs(float(summary_ab[(endpoint, "A0")]["mean"]) - rank[(endpoint, FARS)]["mean"]) < 1e-9,
            "ablation A0 equals FARS")

# ---- 8. evolved parameters of the ten designs ----------------------------------------------------------------
designs = read_csv(RES / "formal-designs.csv")
require(len(designs) == 10, "ten formal designs")
deployment = json.loads((REPO / "pce_current" / "deployment.json").read_text(encoding="utf-8"))
param_rows = []
for d in designs:
    require(d["replace"] == "False" and float(d["wait"]) == 0.0 and d["replacements"] == "0" and d["deferred"] == "0",
            "both restrictions in every design")
    row = {"index": int(d["index"]), "deployed": int(d["index"]) == deployment["index"]}
    for p in PARAMS:
        row[p] = float(d[p])
    row |= {"main": float(d["main"]), "generalisation": float(d["generalisation"])}
    param_rows.append(row)
write_csv("designs.csv", param_rows)
dep = next(r for r in param_rows if r["deployed"])
for p in PARAMS:
    require(abs(dep[p] - float(deployment["policy"]["r2"][p])) < 1e-12, f"deployed {p}")

# ---- 9. pilot stage: per-design means and the original criterion ---------------------------------------------
pilot = study["panels"]["pilot"]
pz = per_method(pilot, "z")
pcases = pilot["cases"]
pilot_rows = []
criterion = {}
for endpoint in SETS:
    idx = [i for i, c in enumerate(pcases) if member(c, endpoint)]
    means = {m: [fmean(d[i] for i in idx) for d in pz[m]] for m in (FARS, *CONTROLS)}
    best_control = min(CONTROLS, key=lambda m: fmean(means[m]))
    threshold = fmean(means[best_control])
    below = sum(v < threshold for v in means[FARS])
    criterion[endpoint] = {"cases": len(idx), "fars": fmean(means[FARS]), "best_control": best_control,
                           "best_mean": threshold, "below": below, "designs": len(means[FARS]),
                           "passed": fmean(means[FARS]) < threshold and below >= 3}
    for m in (FARS, *CONTROLS):
        pilot_rows.append({"set": endpoint, "cases": len(idx), "method": m, "name": NAMES[m],
                           "designs": len(means[m]), "mean": fmean(means[m])})
write_csv("pilot.csv", pilot_rows)

# ---- 10. pre-registered panels: 19 automated designs and five rules ------------------------------------------
hist_rows = []
for panel_key, released_key in (("confirmatory", "old-confirmatory"), ("generalisation", "old-generalisation"),
                                ("tiny", "old-tiny")):
    p = study["panels"][panel_key]
    hz = per_method(p, "z")
    means = {m: fmean(fmean(d) for d in v) for m, v in hz.items()}
    order = sorted(means, key=means.get)
    automated = [m for m in order if m not in RULES]
    for m in order:
        if m not in RULES:
            rel = released[(released_key, m)]
            require(abs(float(rel["mean"]) - means[m]) < 1e-9, f"historical {panel_key} {m}")
        hist_rows.append({"panel": released_key, "cases": len(p["cases"]), "method": m, "name": NAMES.get(m, m),
                          "runs": len(hz[m]), "mean": means[m], "rank_all": order.index(m) + 1,
                          "rank_automated": automated.index(m) + 1 if m in automated else ""})
write_csv("historical.csv", hist_rows)

# ---- 10b. registered family of the pre-registered study: PCE against its four ablations and four baselines -----
sys.path.insert(0, str(REPO))
from rhca.study import statistics as st  # noqa: E402  (the statistics code of the study itself)

FAMILY = ("pce-u-only", "pce-fixed", "pce-random-cases", "pce-score-only", "eoh", "reevo", "evodr", "gphh")
hz = per_method(study["panels"]["confirmatory"], "z")
pce_means = [fmean(d) for d in hz["pce"]]
reg_rows = []
for m in FAMILY:
    other = [fmean(d) for d in hz[m]]
    reg_rows.append({"method": m, "name": NAMES[m], "runs": len(other), "pce_mean": fmean(pce_means),
                     "mean": fmean(other), "difference": fmean(pce_means) - fmean(other),
                     "p": st.rank_sum_p(pce_means, other), "a12": st.a12(pce_means, other)})
for row, adj in zip(reg_rows, st.holm([r["p"] for r in reg_rows]), strict=True):
    row["holm"] = adj
write_csv("registered.csv", reg_rows)

# ---- 10c. holdout panel of PCE-R: PCE-R against the four programs evolved before it ---------------------------
hz = per_method(study["panels"]["holdout"], "z")
r1_means = [fmean(d) for d in hz["pce-revised"]]
hold_rows = []
for m in sorted(hz, key=lambda k: fmean(fmean(d) for d in hz[k])):
    if m == "matched-single":  # the single program of the same PCE-R run, an internal control
        continue
    means = [fmean(d) for d in hz[m]]
    hold_rows.append({"method": m, "name": NAMES.get(m, m), "runs": len(means), "mean": fmean(means),
                      "difference": fmean(r1_means) - fmean(means) if m != "pce-revised" else 0.0,
                      "p": st.rank_sum_p(r1_means, means) if m != "pce-revised" else 1.0})
others = [r for r in hold_rows if r["method"] != "pce-revised"]
for row, adj in zip(others, st.holm([r["p"] for r in others]), strict=True):
    row["holm"] = adj
write_csv("holdout.csv", [{**r, "holm": r.get("holm", "")} for r in hold_rows])
# The single program of each PCE-R run, against the portfolio that the same run returned (paired by run index).
single = [fmean(d) for d in hz["matched-single"]]
require(len(single) == len(r1_means), "one single program per PCE-R run")
write_json("holdout-single.json", {
    "single_mean": fmean(single), "gain": fmean(single) - fmean(r1_means),
    "runs_equal": sum(abs(a - b) < 1e-12 for a, b in zip(single, r1_means, strict=True)),
}, end="")

# ---- 10d. tiny cases: lower bounds of the relaxation and every simulated case mean against them ---------------
bounds = json.loads((REPO / "configs" / "tiny_bounds.json").read_text(encoding="utf-8"))
tiny = study["panels"]["tiny"]
lower = {c["instance_id"]: float(c["lower_bound"]) for c in bounds["cases"]}
require([c["instance_id"] for c in tiny["cases"]] == [c["instance_id"] for c in bounds["cases"]], "tiny case order")
hz = per_method(tiny, "z")
gaps = [v - lower[c["instance_id"]] for runs in hz.values() for d in runs
        for v, c in zip(d, tiny["cases"], strict=True)]
tiny_rows = []
for shop in ("T1", "T2"):
    sel = [c for c in bounds["cases"] if c["instance_id"].split("-")[1] == shop]
    tiny_rows.append({"shop": shop, "cases": len(sel), "proven": sum(bool(c["proven_optimal"]) for c in sel),
                      "zero": sum(abs(float(c["lower_bound"])) < 1e-9 for c in sel),
                      "mean_bound": fmean(float(c["lower_bound"]) for c in sel)})
tiny_rows.append({"shop": "all", "cases": len(bounds["cases"]),
                  "proven": sum(bool(c["proven_optimal"]) for c in bounds["cases"]),
                  "zero": sum(abs(float(c["lower_bound"])) < 1e-9 for c in bounds["cases"]),
                  "mean_bound": fmean(lower.values()), "time_limit": bounds["time_limit_seconds"],
                  "runs_checked": sum(len(v) for v in hz.values()), "case_means_checked": len(gaps),
                  "below": sum(g < -1e-9 for g in gaps), "least_gap": min(gaps)})
# ---- 10e. diagnosis of PCE on the pre-registered test panel, from the released records only --------------------
conf = study["panels"]["confirmatory"]
hz = per_method(conf, "z")


def case_mean(m: str, idx: list[int]) -> float:
    return fmean(fmean(d[i] for i in idx) for d in hz[m])


every = list(range(len(conf["cases"])))
gap = {}
for sc in ("D1", "D3"):
    idx = [i for i, c in enumerate(conf["cases"]) if c["scenario"] == sc]
    gap[sc] = {"cases": len(idx), "pce": case_mean("pce", idx), "rc": case_mean("pce-random-cases", idx),
               "share_of_cases": len(idx) / len(every)}
total_gap = case_mean("pce", every) - case_mean("pce-random-cases", every)
mech = {x["method"]: x for x in study["original_analysis"]["mechanism"]}
use = {x["method"]: x for x in study["original_analysis"]["usage"]}
stages = mech["pce"]["stages"]
kinds = ("unconditional", "conditional")
diagnosis = {
    "gap_total": total_gap,
    "gap": gap,
    "pce_higher_cases": sum(case_mean("pce", [i]) > case_mean("pce-random-cases", [i]) for i in every),
    "cases": len(every),
    "coverage_validation": mech["pce"]["coverage_and_validation_difference"],
    "conditional_children": mech["pce"]["children"]["conditional"],
    "entered_validation": sum(stages[k][s] for k in kinds for s in ("validated", "stopped in validation", "promoted")),
    "stopped_in_validation": sum(stages[k]["stopped in validation"] for k in kinds),
    "promotions": mech["pce"]["promotions"],
    "orders": {m: use[m]["simulated_orders"] for m in ("pce", "pce-random-cases", "random-edits", "pce-single-agent")},
    "rounds_per_run": {m: mech[m]["rounds"] / mech[m]["runs"] for m in ("pce", "pce-single-agent")},
    "truncated_roles": sorted(k for k, v in study["original_analysis"]["tokens_by_role"].items()
                              if v["truncated_share"] > 0 or v["at_limit_share"] > 0),
    "roles": len(study["original_analysis"]["tokens_by_role"]),
    "r1_leaves": [x["complexity"]["leaves"] for x in sorted(study["r1_designs"], key=lambda x: x["index"])],
    "r1_truncated": sum(x["truncated_calls"] for x in study["r1_designs"]),
}
write_json("diagnosis.json", diagnosis)

keys = list(tiny_rows[-1])
write_csv("tiny.csv", [{k: r.get(k, "") for k in keys} for r in tiny_rows])

# ---- 10d. data of the run-level, configuration, ablation and search figures -----------------------------------
# (a) every design run: its mean on the two test sets and its design cost
designs_by = {(d["method"], d["index"]): d for d in study["designs"]}
r1_by = {d["index"]: d for d in r1}
set_idx = {e: [i for i, c in enumerate(cases) if member(c, e)] for e in SETS}
run_rows = []
for run in sorted(formal["runs"], key=lambda r: (r["method"], r["index"])):
    m, i = run["method"], run["index"]
    values = [float(v) for v in formal["solvers"][run["solver"]]["z"]]
    if m == FARS:
        u = study["design_usage"]["formal"][i]  # written in run order by pce_current/publish.py
        use = (u["calls"], u["output_tokens"], u["simulated_orders"])
    else:
        d = r1_by[i] if m == "pce-revised" else designs_by[(m, i)]
        require(d["program_id"] == run["program_id"] and d["seed"] == run["seed"], f"design record of {m} {i}")
        use = (d["calls"], d["tokens"]["output_tokens_charged"], d["ledger"]["simulated_orders"])
    run_rows.append({"method": m, "name": NAMES[m], "index": i,
                     **{e: fmean(values[k] for k in set_idx[e]) for e in SETS},
                     "calls": use[0], "tokens": use[1], "orders": use[2]})
for m in (FARS, *CONTROLS):
    mine = [r for r in run_rows if r["method"] == m]
    c = next(r for r in cost_rows if r["method"] == m)
    require(all(abs(fmean(r[k] for r in mine) - float(c[k])) < 1e-6 for k in ("calls", "tokens", "orders")),
            f"run-level cost of {m} against its mean")
    require(all(abs(fmean(r[e] for r in mine) - rank[(e, m)]["mean"]) < 1e-9 for e in SETS), f"run means of {m}")
write_csv("runs.csv", run_rows)

# (b) the 24 configurations of the main set: FARS against the best of the six compared methods in each
config_rows = []
for size in ("S", "M", "L"):
    for scenario in ("D1", "D3"):
        for load in (0.9, 1.2):
            for relocation in (0.5, 2.0):
                idx = [i for i in main_idx if (cases[i]["size"], cases[i]["scenario"], cases[i]["load"],
                                               cases[i]["relocation"]) == (size, scenario, load, relocation)]
                require(len(idx) == 4, "four main-set cases per configuration")
                means = {m: fmean(fmean(d[i] for i in idx) for d in z[m]) for m in (FARS, *CONTROLS)}
                best_c = min(CONTROLS, key=means.get)
                config_rows.append({
                    "size": size, "scenario": scenario, "load": load, "relocation": relocation,
                    **{m: means[m] for m in (FARS, *CONTROLS)}, "best_control": best_c, "best_name": NAMES[best_c],
                    "difference": means[FARS] - means[best_c],
                    "relative": 100.0 * (means[FARS] - means[best_c]) / means[best_c],
                    "rank": sorted(means, key=means.get).index(FARS) + 1})
require(len(config_rows) == 24, "24 configurations")
write_csv("configurations.csv", config_rows)

# (c) the change of every design run under each ablation on the two test sets
measurements = json.load(gzip.open(RES / "ablation" / "measurements.json.gz"))
require(sorted(r["index"] for r in measurements) == list(range(10)), "ten ablation records")
ab_run_rows = []
for rec in sorted(measurements, key=lambda r: r["index"]):
    base = [float(v) for v in formal["solvers"][rec["a0"]]["z"]]
    for arm in ("A1", "A2", "A3", "A4", "A5"):
        changed = [float(v) for v in rec["scores"][arm]["formal"]["z"]]
        for e in SETS:
            ab_run_rows.append({"panel": e, "arm": arm, "index": rec["index"],
                                "change": fmean(changed[k] - base[k] for k in set_idx[e])})
for r in ab_rows:
    if r["panel"] in SETS and r["arm"] != "A0":
        mine = [x["change"] for x in ab_run_rows if (x["panel"], x["arm"]) == (r["panel"], r["arm"])]
        require(len(mine) == 10 and abs(fmean(mine) - r["change"]) < 1e-9, f"ablation runs {r['panel']} {r['arm']}")
write_csv("ablation-runs.csv", ab_run_rows)

# (d) search dynamics of the pre-registered study: the test mean of the program that a run would return at a given
# number of simulated orders, averaged over the runs of a method (a run keeps its final output after it stops)
conf = study["panels"]["confirmatory"]
hist_mean = {r["method"]: r["mean"] for r in hist_rows if r["panel"] == "old-confirmatory"}
GRID = [10 ** (3.5 + 0.0125 * k) for k in range(0, 249)]  # 3,162 to 3.98 million simulated orders
dyn_rows = []
for m in sorted({d["method"] for d in study["designs"]}):
    records = [d for d in study["designs"] if d["method"] == m]
    steps = [[(s["simulated_orders"], s["test_mean_tardiness"]) for s in d["trajectory"]] for d in records]
    require(all(st_[0][0] <= st_[-1][0] <= d["ledger"]["simulated_orders"] for st_, d in zip(steps, records)),
            f"trajectory order of {m}")
    require(abs(fmean(st_[-1][1] for st_ in steps) - hist_mean[m]) < 1e-9, f"final outputs of {m}")
    first = max(st_[0][0] for st_ in steps)
    last = max(d["ledger"]["simulated_orders"] for d in records)
    xs = sorted({x for x in GRID if first <= x <= last} | {float(first), float(last)})
    for x in xs:
        dyn_rows.append({"method": m, "name": NAMES.get(m, m), "compared": m in CONTROLS, "orders": x,
                         "test_mean": fmean(max((s for s in st_ if s[0] <= x), key=lambda s: s[0])[1]
                                            for st_ in steps)})
write_csv("dynamics.csv", dyn_rows)
old_runs = {(r["method"], r["index"]): fmean(float(v) for v in conf["solvers"][r["solver"]]["z"])
            for r in conf["runs"] if r["method"] in (FARS, "pce-revised")}
end_rows = []
for m in (FARS, "pce-revised"):
    for i in range(10):
        orders = study["design_usage"]["formal"][i]["simulated_orders"] if m == FARS else \
            r1_by[i]["ledger"]["simulated_orders"]
        end_rows.append({"method": m, "name": NAMES[m], "index": i, "orders": orders, "test_mean": old_runs[(m, i)]})
    require(abs(fmean(r["test_mean"] for r in end_rows if r["method"] == m) - hist_mean[m]) < 1e-9, f"old test {m}")
write_csv("dynamics-ends.csv", end_rows)

# (e) A5: the matched-budget random search of every design run, with the test means of its selected parameters
random_search = json.loads((RES / "ablation" / "random-search.json").read_text(encoding="utf-8"))
require([t["index"] for t in random_search] == list(range(10)), "ten random-search records")
design_py = (REPO / "pce_ablation" / "design.py").read_text(encoding="utf-8")
unit = {k: int(design_py.split(f"{k} = ")[1].split()[0]) for k in ("DEVELOPMENT_ORDERS", "VALIDATION_ORDERS")}
by_index = {rec["index"]: rec for rec in measurements}
rs_rows = []
for t in random_search:
    i, plan = t["index"], t["budget"]
    used = study["design_usage"]["formal"][i]["simulated_orders"]
    charged = (plan["candidates"] + 1) * unit["DEVELOPMENT_ORDERS"] + (plan["finalists"] + 1) * unit["VALIDATION_ORDERS"]
    require(charged == plan["simulated_orders"] == used, f"budget of random search {i} equals that of FARS run {i}")
    require(len(t["shortlist"]) == plan["finalists"] and t["winner"] in t["shortlist"], f"shortlist of random search {i}")
    require(t["program"]["replace"] is False and float(t["program"]["wait"]) == 0.0, "random search without both options")
    changed = [float(v) for v in by_index[i]["scores"]["A5"]["formal"]["z"]]
    rs_rows.append({"index": i, "candidates": plan["candidates"], "finalists": plan["finalists"],
                    "orders": plan["simulated_orders"], "winner": t["winner"],
                    **{p: float(t["program"][p]) for p in PARAMS},
                    **{e: fmean(changed[k] for k in set_idx[e]) for e in SETS}})
for e in SETS:
    require(abs(fmean(r[e] for r in rs_rows) - float(summary_ab[(e, "A5")]["mean"])) < 1e-9, f"A5 mean on {e}")
write_csv("random-search.csv", rs_rows)

# (f) rules: the settings saved with the evaluated rules, and their means on the tuning cases of the present
# configurations (the grid of configs/tuned_rules.json was simulated on these cases)
tuned = json.loads((REPO / "configs" / "tuned_rules.json").read_text(encoding="utf-8"))
saved = {}
for prog in study["programs"].values():
    if "rule" in prog:
        require(saved.setdefault(prog["rule"], prog["parameters"]) == prog["parameters"], f"one setting of {prog['rule']}")
rule_rows = []
for rule in ("Fixed-ATC", "Periodic-ATC", "Urgent-ATC", "RH-ALNS"):
    grid = tuned["rules"][rule]["grid"]
    mine = next(g for g in grid if g["parameters"] == saved[rule])
    least = min(grid, key=lambda g: g["mean_tardiness"])
    rule_rows.append({"rule": rule, "settings": len(grid), "cases": tuned["cases"],
                      **{k: saved[rule].get(k, "") for k in ("atc_k", "period_minutes", "alns_iterations", "alns_moves")},
                      "mean": mine["mean_tardiness"], "tardy_share": mine["tardy_share"],
                      "grid_best": least["mean_tardiness"], "is_best": mine is least,
                      "best_atc_k": least["parameters"]["atc_k"]})
write_csv("rules.csv", rule_rows)

# (g) trajectory audit of FARS on every panel (results/manifest.json)
manifest = json.loads((RES / "manifest.json").read_text(encoding="utf-8"))
selected = manifest["evidence"]["selected_trajectories"]
audit = {"panels": {k: {f: int(v[f]) for f in ("study", "supplement", "episodes", "orders", "events",
                                                "reconfigurations", "worker", "robot", "detachments")}
                    for k, v in selected.items()}}
audit["episodes"] = sum(v["episodes"] for v in audit["panels"].values())
audit["orders"] = sum(v["orders"] for v in audit["panels"].values())
audit["replacements"] = sum(v["worker"] + v["robot"] + v["detachments"] for v in audit["panels"].values())
audit["records"] = {k: v["observations"] for k, v in manifest["panels"].items()}
audit["cases"] = {k: v["cases"] for k, v in manifest["panels"].items()}
audit["runs"] = {k: v["runs"] for k, v in manifest["panels"].items()}
require(audit["panels"]["formal"]["episodes"] == int(actions[FARS]["episodes"]), "formal trajectories of FARS")
write_json("audit.json", audit)

# ---- 11. scalar summary --------------------------------------------------------------------------------------
best = {e: min(CONTROLS, key=lambda m: rank[(e, m)]["mean"]) for e in SETS + SUBSETS}
reported = [c for c in cases if member(c, "main") or member(c, "generalisation")]
require(len(reported) == len(cases), "the two sets cover the formal panel")
summary = {
    "best_control": best,
    "criterion": criterion,
    "pilot_usage": {k: fmean(x[k] for x in pilot_usage) for k in pilot_usage[0]},
    "design_count_controls": sum(len(z[m]) for m in CONTROLS),
    "control_episodes": sum(int(actions[m]["episodes"]) for m in CONTROLS),
    "control_reconfigurations": sum(int(actions[m]["reconfigurations"]) for m in CONTROLS),
    "fars_episodes": int(actions[FARS]["episodes"]),
    "orders_formal_per_design": sum(c["orders"] for c in cases),
    # recorded charge of one complete candidate evaluation in the design runs (pce_ablation/design.py)
    "evaluation_orders": {"development": unit["DEVELOPMENT_ORDERS"], "validation": unit["VALIDATION_ORDERS"]},
    # the cases of all two test sets, and those of the main and generalization sets, which the manuscript reports
    "cases_all_sets": {"cases": len(cases), **{s: sum(c["size"] == s for c in cases) for s in ("S", "M", "L")}},
    "cases_main_text": {"cases": len(reported), **{s: sum(c["size"] == s for c in reported) for s in ("S", "M", "L")}},
}
write_json("summary.json", summary)
print("derived:", ", ".join(sorted(p.name for p in OUT.iterdir())))
