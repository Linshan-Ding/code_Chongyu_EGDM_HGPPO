#!/usr/bin/env python3
"""Tables and result macros of the manuscript and its supplement, generated from the released results.

Run from the code repository root, after derive.py:

    python paper_assets/scripts/derive.py
    PAPER_ROOT=../latex_ieee_chongyu_egdm_hgppo python paper_assets/scripts/make_tables.py

Writes <paper>/tables/*.tex and <paper>/macros/results.tex. Every experimental number of the manuscript is printed
through these files. Each qualitative claim of the fact lists (paper_assets/facts/*.md, [A1], [A2], ...) is asserted
below under the same tag, so a changed result stops the build instead of leaving a stale sentence. Published result
files are read only.

Sources. The paper method is PCE (code name pce-incumbent-only), chosen after the second study (pce-ablation-v1) had
been evaluated. The second study ran PCE, PCE-T (fixed-pooled) and PCE-U (pce-u-only) from the cold program and reused
the test (formerly blind) and transfer cases of the first study (formal-v4), whose eight other methods supply the
historical comparators. outputs/manuscript/ holds the paper's own rebuild of these results.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean as avg, quantiles, stdev

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import inspect  # noqa: E402

from agent.formal import evolution  # noqa: E402
from agent.formal.design_client import ROLES  # noqa: E402
from agent.formal.outer import ALLOCATIONS, DEFAULT_WORKFLOW, SPACE, TOKEN_SPLITS  # noqa: E402
from agent.formal.protocol import EPS, LIMIT, ONLINE_SEEDS, PHASES, SIZES  # noqa: E402
from reproducibility.formal_v4_paper import PANELS  # noqa: E402

MAN = REPO / "outputs" / "manuscript"
ABL = REPO / "outputs" / "pce-ablation-v1"
F4 = REPO / "outputs" / "formal-v4" / "formal"
OLD = REPO / "outputs" / "paper"
DERIVED = REPO / "paper_assets" / "derived"
OLD_DERIVED = REPO / "paper_assets" / "formal-v4" / "derived"


def default_paper() -> Path:
    if os.environ.get("PAPER_ROOT"):
        return Path(os.environ["PAPER_ROOT"])
    for c in (REPO.parent / "latex_ieee_chongyu_egdm_hgppo", REPO.parent / "paper", REPO / "paper"):
        if (c / "main.tex").exists():
            return c
    return REPO.parent / "paper"


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--paper", type=Path, default=default_paper())
args = ap.parse_args()
TABLES = args.paper / "tables"
MACROS = args.paper / "macros"
TABLES.mkdir(parents=True, exist_ok=True)
MACROS.mkdir(parents=True, exist_ok=True)

PCE, PCET, PCEU, LLM = "pce-incumbent-only", "fixed-pooled", "pce-u-only", "always"
ARMS = (PCE, PCET, PCEU)
VARIANTS = (PCET, PCEU, LLM)
LLM_BASELINES = ("eoh", "evodr")
BASELINES = ("eoh", "evodr", "Graph-Residual", "Urgent-ATC", "Periodic-ATC", "RH-ALNS", "RH-MILP")
RH = ("Periodic-ATC", "RH-ALNS", "RH-MILP")
RULES = ("Urgent-ATC", "Periodic-ATC", "RH-ALNS", "RH-MILP")
ALL = (PCE, *VARIANTS, *BASELINES)
NAME = {PCE: "PCE", PCET: "PCE-T", PCEU: "PCE-U", LLM: "PCE-T+LLM", "eoh": "EoH", "evodr": "EvoDR",
        "Graph-Residual": "Graph-Residual", "Urgent-ATC": "Urgent-ATC", "Periodic-ATC": "Periodic-ATC",
        "RH-ALNS": "RH-ALNS", "RH-MILP": "RH-MILP", "adaptive": "PCE-T+gated", "random-workflow": "PCE-T+random"}
KEY = {PCE: "PCE", PCET: "PCET", PCEU: "PCEU", LLM: "LLM", "eoh": "EoH", "evodr": "EvoDR", "Graph-Residual": "Graph",
       "Urgent-ATC": "Urgent", "Periodic-ATC": "Periodic", "RH-ALNS": "ALNS", "RH-MILP": "MILP",
       "adaptive": "Gated", "random-workflow": "Random"}
SEEDS = (101, 211, 307)
SEED_NAMES = {101: "A", 211: "B", 307: "C"}
macros: dict[str, str] = {}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def macro(name: str, value) -> None:
    assert name.isalpha(), f"macro names are letters only: {name}"
    assert name not in macros, f"macro defined twice: {name}"
    macros[name] = str(value)


def num(x: float, nd: int = 1) -> str:
    s = f"{x:,.{nd}f}"
    return s[1:] if s.startswith("-") and float(s.replace(",", "")) == 0 else s


def signed(x: float, nd: int = 1) -> str:
    """A signed number in math mode, so that the minus sign is typeset as a minus."""
    s = f"{x:.{nd}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return f"${s}$"


def pval(p: float) -> str:
    return f"{p:.3f}" if p >= 0.001 else r"$<$0.001"


def ci(lo: float, hi: float, nd: int = 1) -> str:
    return f"$[{lo:.{nd}f}, {hi:.{nd}f}]$"


def thousands(n: int) -> str:
    return f"{n:,}"


def write_table(name: str, colspec: str, header: list[str], rows: list[list[str]], groups: dict[int, str] | None = None,
                head: list[str] | None = None) -> None:
    lines = ["% generated by paper_assets/scripts/make_tables.py -- do not edit by hand",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", *(head or []), " & ".join(header) + r" \\", r"\midrule"]
    for i, row in enumerate(rows):
        if groups and i in groups:
            lines.append(groups[i])
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[table] {TABLES / name}.tex ({len(rows)} rows)")


# ================================================================ inputs
paper = read_json(MAN / "paper-method.json")
assert paper["paper_primary"] == PCE and paper["selection"] == "post_hoc_after_supplemental_results"
assert paper["formal_v4_registered_primary"] == LLM and paper["supplemental_registered_primary"] == PCET
ranking = {(r["panel"], r["method"]): r for r in read_csv(MAN / "deployment-ranking.csv")}
seed_summary = {(r["panel"], r["method"]): r for r in read_csv(MAN / "seed-summary.csv")}
by_seed = {(r["panel"], r["method"], int(r["design_seed"])): float(r["mean_tardiness"]) for r in read_csv(MAN / "by-seed.csv")}
contrasts = {(r["method_a"], r["method_b"]): r for r in read_csv(MAN / "paired-contrasts.csv")}
dsize = {(r["panel"], r["size"], r["method"]): r for r in read_csv(MAN / "deployment-by-size.csv")}
candidates = read_csv(MAN / "conditional-candidates.csv")
mech = read_json(MAN / "mechanism.json")
deployment = read_json(MAN / "deployment.json")
abl = read_json(ABL / "summary.json")
round_costs = read_csv(ABL / "round-costs.csv")
contrast_seeds = read_csv(ABL / "blind" / "paired-contrasts-by-seed.csv")

vs = {(r["panel"], r["method"]): r for r in read_csv(DERIVED / "deployed-vs-pce.csv")}
vs_size = {(r["panel"], r["size"], r["method"]): r for r in read_csv(DERIVED / "deployed-by-size.csv")}
dtimes = {(r["panel"], r["method"], r["size"]): r for r in read_csv(DERIVED / "decision-times.csv")}
factor_rows = read_csv(DERIVED / "factor-means.csv")
curves = read_csv(DERIVED / "curves.csv")
seed_rows = read_csv(DERIVED / "seed-means.csv")
arms = {r["arm"]: r for r in read_csv(DERIVED / "mechanism-arms.csv")}
eligible_h = read_csv(DERIVED / "eligible-h-vs-u.csv")
lineage = read_csv(DERIVED / "deployed-lineage.csv")
structure = read_json(DERIVED / "deployed-structure.json")
agent_calls = {(r["study"], r["method"], r["role"]): r for r in read_csv(DERIVED / "agent-calls.csv")}
search_stats = {(r["study"], r["method"]): r for r in read_csv(DERIVED / "search-stats.csv")}
slot_rows = {(r["arm"], r["operator"]): r for r in read_csv(DERIVED / "slot-operators.csv")}
round_use = {(r["arm"], r["quantity"]): r for r in read_csv(DERIVED / "round-use.csv")}

f4_costs = {r["method"]: r for r in read_csv(F4 / "design-costs-by-method.csv")}
f4_activation = read_csv(F4 / "outer-activation.csv")
f4_tuning = read_json(F4 / "rule-tuning.json")
f4_graph = read_json(F4 / "graph-training.json")
f4_deploy = {m: read_json(F4 / "deployment" / f"{m}.json") for m in (*RULES, "Graph-Residual")}
f4_online = read_json(F4 / "online-information.json")
f4_traj = read_csv(F4 / "incumbent-trajectories.csv")
f4_freeze = read_json(F4 / "freeze.json")
old_main = {r["method"]: r for r in read_csv(OLD / "main.csv")}
old_replay = read_json(OLD / "schedule-replay-audit.json")
old_registered = {r["method"]: r for r in read_csv(OLD_DERIVED / "blind-registered.csv")}

mean = {m: float(ranking["blind", m]["mean_tardiness"]) for m in ALL}
tmean = {m: float(ranking["transfer", m]["mean_tardiness"]) for m in ALL}
for panel in ("blind", "transfer"):
    for m in ALL:
        a, b = ranking[panel, m], vs[panel, m]
        assert abs(float(a["mean_tardiness"]) - float(b["mean_tardiness"])) < 1e-9 and a["case_best"] == b["case_best"], \
            f"the derived comparison reproduces the released ranking: {panel} {m}"
test_vs = {m: vs["blind", m] for m in ALL if m != PCE}
trans_vs = {m: vs["transfer", m] for m in ALL if m != PCE}
assert all(int(r["holm_p"] != "") for r in test_vs.values())

# ================================================================ study design
macro("NCasesTest", sum(n for _, n in PANELS["blind"].values()))
macro("NCasesTransfer", sum(n for _, n in PANELS["transfer"].values()))
macro("NCasesSelection", paper["selection_cases"])
macro("NCasesDiag", 36)
macro("NCasesTuning", 36)
macro("NSettings", 36)
macro("NCasesPerSettingTest", sum(n for _, n in PANELS["blind"].values()) // 36)
macro("NCasesPerSettingSel", paper["selection_cases"] // 36)
macro("NOrdersS", PANELS["blind"]["S"][0])
macro("NOrdersM", PANELS["blind"]["M"][0])
macro("NOrdersL", PANELS["blind"]["L"][0])
macro("NOrdersTransferM", PANELS["transfer"]["M"][0])
macro("NOrdersTransferL", PANELS["transfer"]["L"][0])
macro("NDiscovery", PHASES["discovery"])
macro("NPanelA", PHASES["a"])
macro("NPanelB", PHASES["b"])
macro("NConfirm", PHASES["a"] + PHASES["b"])
macro("NPromotion", PHASES["promotion"])
macro("NDevCases", thousands(len(SEEDS) * 30 * sum(PHASES.values())))
macro("BudgetCalls", LIMIT["calls"])
macro("BudgetTokens", thousands(LIMIT["output_tokens"]))
macro("BudgetCandidates", LIMIT["candidate_episodes"])
macro("BudgetPromotion", LIMIT["promotion_episodes"])
macro("PromotionPrograms", LIMIT["promotion_episodes"] // PHASES["promotion"])
split = TOKEN_SPLITS[DEFAULT_WORKFLOW["token_split"]]
macro("TokensDiagnosis", thousands(split["diagnosis"]))
macro("TokensDesign", thousands(split["design"]))
macro("TokensRepair", thousands(split["repair"]))
assert sum(split.values()) == LIMIT["output_tokens"], "the default token split uses the whole round budget"
alloc = ALLOCATIONS[DEFAULT_WORKFLOW["allocation"]]
macro("NSlots", alloc["slots"])
macro("NConfirmPairs", alloc["confirm_pairs"])
assert alloc == {"slots": 4, "confirm_pairs": 1} and DEFAULT_WORKFLOW["parent_rule"] == "incumbent" \
    and DEFAULT_WORKFLOW["discovery_rule"] == "mean" and DEFAULT_WORKFLOW["confirmation_rule"] == "pooled", \
    "the default workflow edits the incumbent, ranks by the mean paired difference and pools the two panels"
assert 4 * (2 * alloc["slots"] + 2) + 8 * (2 * alloc["confirm_pairs"] + 1) == LIMIT["candidate_episodes"], \
    "the default allocation spends exactly the candidate-episode budget"
# agents and micro-population: the two roles of the inner LLM, the population caps and the limits per round
macro("NChildren", 2 * alloc["slots"])
macro("TokensDesignAgent", thousands(split["design"] + split["repair"]))
macro("NPopulation", evolution.POPULATION_LIMIT["paired-program"])
macro("NPopulationBaseline", evolution.POPULATION_LIMIT["idea-program"])
assert evolution.POPULATION_LIMIT == {"paired-program": 6, "idea-program": 3, "edge-priority": 3}, \
    "A42: the population holds at most six programs under PCE and its variants and at most three under the EoH and EvoDR adaptations"
generate = inspect.getsource(evolution._generate)
receipts = defaultdict(lambda: defaultdict(list))            # first study: method -> role -> output tokens of each request
for r in read_csv(F4 / "inner-receipts.csv"):
    parts = r["path"].split("/")
    receipts[parts[1]][parts[5][3:]].append(int(r["output_tokens"] or 0))
assert tuple(ROLES) == ("diagnosis", "design", "repair") == tuple(split) \
    and generate.index('"diagnosis",') < generate.index('ask("design", instruction, packet)') \
    < generate.index('ask("repair", instruction, repair_packet)') and "IDEA" in generate and "PRIORITY" in generate \
    and all(len(receipts[m]["diagnosis"]) == len(receipts[m]["design"]) == 90 >= len(receipts[m]["repair"]) > 0
            for m in (PCET, LLM, *LLM_BASELINES)) \
    and all(max(receipts[m][role]) <= split[role] for m in (PCET, *LLM_BASELINES) for role in split), \
    "A43: every LLM-based design method sends a diagnosis and a design request in every round and repairs failed edits with the design instruction, within the same output-token caps for PCE-T, EoH and EvoDR"
assert "at most 400 characters" in evolution.DIAGNOSE and "<= 400" in generate
macro("HypothesisChars", 400)
assert "history[-4:]" in inspect.getsource(evolution._evidence)
macro("NFeedbackRounds", 4)
assert evolution.VARIATION[DEFAULT_WORKFLOW["variation"]] == ("local", "crossover", "rewrite", "transfer") \
    and DEFAULT_WORKFLOW["donor_rule"] == "recent-best" and DEFAULT_WORKFLOW["token_split"] == "balanced", \
    "the default slots ask for a local change, a crossover, a rewrite and a transfer"
f4_design = read_json(F4 / "design-audit.json")
assert f4_design["registered_round_limits"] == abl["design"]["registered_round_limits"] == LIMIT \
    and f4_design["common_cold_program"] == abl["design"]["common_cold_program"], \
    "A41: both studies registered the same limits per round and started every run from the same cold program"
assert len(BASELINES) == 7 and len(ALL) == 11 and len(LLM_BASELINES) == 2 and len(SEEDS) == 3 and alloc["slots"] == 4 \
    and evolution.POPULATION_LIMIT["paired-program"] == 6, \
    "the abstract and the introduction spell out seven baselines, eleven programs, two LLM-based baselines, three runs, four edits and a population of six"
macro("NOnlineSeeds", len(ONLINE_SEEDS))
macro("NSpaceFields", len(SPACE))
macro("NRounds", abl["design"]["completed_rounds"] // 9)
macro("NRuns", len(SEEDS))
macro("NChains", abl["design"]["independent_chains"])
macro("NRoundsTotal", abl["design"]["completed_rounds"])
assert abl["design"]["completed_rounds"] == 270 and abl["design"]["independent_chains"] == 9

size_rows = []
for label, size, orders, cases in [("S", "S", *PANELS["blind"]["S"]), ("M", "M", *PANELS["blind"]["M"]),
                                    ("L", "L", *PANELS["blind"]["L"]),
                                    ("M (transfer)", "M", *PANELS["transfer"]["M"]),
                                    ("L (transfer)", "L", *PANELS["transfer"]["L"])]:
    stages, cells, workers, robots, _, products = SIZES[size]
    size_rows.append([label, str(stages), str(cells), str(workers), str(robots), str(products), str(orders), str(cases)])
write_table("instances", "@{}lrrrrrrr@{}",
            ["Size", "$K$", r"$|\mathcal{M}|$", r"$|\mathcal{H}|$", r"$|\mathcal{R}|$", r"$|\mathcal{V}|$", "Orders", "Cases"],
            size_rows)

# ================================================================ compared methods
par = {m: f4_deploy[m]["descriptor"].get("parameters", {}) for m in RULES}
assert par["Periodic-ATC"] == {"period_minutes": 20.0, "atc_k": 1.0}
assert par["Urgent-ATC"] == {"atc_k": 1.0}
assert par["RH-MILP"] == {"milp_seconds": 0.4, "milp_moves": 1}
assert par["RH-ALNS"] == {"alns_iterations": 20, "alns_moves": 2}
# The Method column cites the method that was adapted (EoH, EvoDR) or the technique on which a baseline is built (the
# ATC index, a graph network for scheduling, ALNS, the HiGHS solver). The methods of this paper carry no reference.
METHOD_REFS = {"EoH": "liu2024eoh", "EvoDR": "qiu2026evodr", "Graph-Residual": "song2023fjsp",
               "Urgent-ATC": "vepsalainen1987atc", "Periodic-ATC": "vepsalainen1987atc", "RH-ALNS": "ropke2006alns",
               "RH-MILP": "huangfu2018highs"}
OWN_METHODS = ("PCE", "PCE-T", "PCE-U", "PCE-T+LLM")
FIRST_STUDY = ("PCE-T+LLM", *METHOD_REFS)


def method_cell(name: str) -> str:
    ref = rf"~\cite{{{METHOD_REFS[name]}}}" if name in METHOD_REFS else ""
    return name + ref + (r"$^\ast$" if name in FIRST_STUDY else "")


method_rows = [
    ["PCE", "LLM program evolution",
     f"paired children, incumbent-referenced confirmation, population {evolution.POPULATION_LIMIT['paired-program']}"],
    ["PCE-T", "variant of PCE", "conditional child must also beat its twin"],
    ["PCE-U", "variant of PCE", "unconditional children only"],
    ["PCE-T+LLM", "variant of PCE", "PCE-T, outer LLM rewrites the workflow"],
    ["EoH", "LLM heuristic evolution", "idea and program pairs, population 3"],
    ["EvoDR", "LLM rule evolution", "dispatching expression, population 3"],
    ["Graph-Residual", "learned policy", "graph network over relocation plans"],
    ["Urgent-ATC", "rule", rf"greedy relocation at every event, $\xi={par['Urgent-ATC']['atc_k']:g}$"],
    ["Periodic-ATC", "rule", rf"relocation every {par['Periodic-ATC']['period_minutes']:g} min, $\xi={par['Periodic-ATC']['atc_k']:g}$"],
    ["RH-ALNS", "rolling horizon", rf"ALNS, {par['RH-ALNS']['alns_iterations']} iterations, at most {par['RH-ALNS']['alns_moves']} moves"],
    ["RH-MILP", "rolling horizon", rf"MILP, {par['RH-MILP']['milp_seconds']:g} s limit, at most {par['RH-MILP']['milp_moves']} move"],
]
assert [r[0] for r in method_rows] == [*OWN_METHODS, *METHOD_REFS], "Table III lists the four own methods, then the seven baselines"
assert len(METHOD_REFS) == 7 and not set(OWN_METHODS) & set(METHOD_REFS), "the seven baselines carry a reference, the own methods none"
method_rows = [[method_cell(r[0]), *r[1:]] for r in method_rows]
write_table("methods", r"@{}l>{\raggedright\arraybackslash}p{1.72cm}>{\raggedright\arraybackslash}p{3.3cm}@{}",
            ["Method", "Family", "Setting"], method_rows)

# ================================================================ deployed programs: test and transfer panels
order = sorted(ALL, key=lambda m: mean[m])
assert order[0] == PCE, "A1: the deployed PCE program has the lowest test mean tardiness of the eleven programs"
assert all(float(test_vs[b]["holm_p"]) < 0.05 and float(test_vs[b]["primary_minus_method"]) < 0 for b in BASELINES), \
    "A2: post hoc, PCE beats each of the seven baselines on the test panel with Holm p < 0.05 over ten comparisons"
assert float(test_vs[LLM]["holm_p"]) > 0.05 and float(test_vs[PCET]["holm_p"]) < 0.05 and float(test_vs[PCEU]["holm_p"]) < 0.05, \
    "A3: post hoc, the difference to PCE-T+LLM is not significant, those to PCE-T and PCE-U are"
assert all(int(r["holm_family_size"]) == 2 for r in contrasts.values()) if "holm_family_size" in next(iter(contrasts.values())) else True
p95 = {m: float(ranking["blind", m]["mean_case_p95_ms"]) for m in ALL}
rows = []
for m in order:
    t, v, tv = mean[m], test_vs.get(m), trans_vs.get(m)
    name = rf"\textbf{{{NAME[m]}}}" if m == PCE else NAME[m]
    if m == PCE:
        rows.append([name, rf"\textbf{{{num(t, 2)}}}", "--", "--", "--", "--", num(tmean[m], 2), "--", "--", f"{p95[m]:.0f}"])
    else:
        rows.append([name, num(t, 2), signed(float(v["primary_minus_method"]), 2),
                     ci(float(v["ci95_low"]), float(v["ci95_high"]), 2), f"{v['wins']}/{v['ties']}/{v['losses']}",
                     pval(float(v["holm_p"])), num(tmean[m], 2), signed(float(tv["primary_minus_method"]), 2),
                     pval(float(tv["holm_p"])), f"{p95[m]:.0f}"])
best_t = min(range(len(rows)), key=lambda i: tmean[order[i]])
rows[best_t][6] = rf"\textbf{{{rows[best_t][6]}}}"
write_table("deployed", "@{}lrrrrrrrrr@{}",
            ["Method", r"$\bar{T}$", r"$\Delta$", "95\\% CI", "W/T/L", r"$p_{\mathrm{Holm}}$", r"$\bar{T}$", r"$\Delta$",
             r"$p_{\mathrm{Holm}}$", "P95"], rows,
            head=[r"& \multicolumn{5}{c}{Test panel (" + str(sum(n for _, n in PANELS["blind"].values())) + r" cases)} & "
                  r"\multicolumn{3}{c}{Transfer panel (" + str(sum(n for _, n in PANELS["transfer"].values())) + r" cases)} & \\",
                  r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}"])
best = min(BASELINES, key=lambda m: mean[m])
assert best == "eoh"
macro("BestBaselineName", NAME[best])
for m in ALL:
    macro(f"Mean{KEY[m]}", num(mean[m], 2))
    macro(f"TMean{KEY[m]}", num(tmean[m], 2))
    if m != PCE:
        v, tv = test_vs[m], trans_vs[m]
        macro(f"Delta{KEY[m]}", signed(float(v["primary_minus_method"]), 2))
        macro(f"AbsDelta{KEY[m]}", num(-float(v["primary_minus_method"]), 2))
        macro(f"CI{KEY[m]}", ci(float(v["ci95_low"]), float(v["ci95_high"]), 2))
        macro(f"PHolm{KEY[m]}", pval(float(v["holm_p"])))
        macro(f"Wins{KEY[m]}", v["wins"])
        macro(f"Losses{KEY[m]}", v["losses"])
        macro(f"Rel{KEY[m]}", num(100 * (mean[m] - mean[PCE]) / mean[m]))
        macro(f"TDelta{KEY[m]}", signed(float(tv["primary_minus_method"]), 2))
        macro(f"TPHolm{KEY[m]}", pval(float(tv["holm_p"])))
macro("CaseBestPCE", ranking["blind", PCE]["case_best"])
macro("ImpvOverBest", num(100 * (mean[best] - mean[PCE]) / mean[best]))
macro("ImpvOverWorst", num(100 * (max(mean[b] for b in BASELINES) - mean[PCE]) / max(mean[b] for b in BASELINES)))
macro("PHolmMaxBaseline", pval(max(float(test_vs[b]["holm_p"]) for b in BASELINES)))
macro("MinWinsBaseline", min(int(test_vs[b]["wins"]) for b in BASELINES))
macro("MaxWinsBaseline", max(int(test_vs[b]["wins"]) for b in BASELINES))
macro("GapRHMin", num(min(-float(test_vs[m]["primary_minus_method"]) for m in RH), 2))
macro("RelRHMin", num(min(100 * (mean[m] - mean[PCE]) / mean[m] for m in RH)))
macro("RelRHMax", num(max(100 * (mean[m] - mean[PCE]) / mean[m] for m in RH)))
macro("RelLLMBaselineMin", num(min(100 * (mean[m] - mean[PCE]) / mean[m] for m in LLM_BASELINES)))
macro("RelLLMBaselineMax", num(max(100 * (mean[m] - mean[PCE]) / mean[m] for m in LLM_BASELINES)))

# per-case differences by size (Fig. 6)
rel = defaultdict(list)
for r in read_csv(DERIVED / "paired-differences.csv"):
    rel[r["method"], r["size"]].append(float(r["relative"]))
quart = {k: quantiles(v, n=4) for k, v in rel.items()}
assert all(quart[b, s][1] < 0 for b in BASELINES for s in "SML"), \
    "A4: the median per-case difference of PCE is negative against every baseline at every size"
upper_neg = sorted(b for b in BASELINES if all(quart[b, s][2] < 0 for s in "SML"))
upper_neg_names = [NAME[b] for b in upper_neg]
assert len(upper_neg_names) >= 2
macro("UpperNegNames", ", ".join(upper_neg_names[:-1]) + " and " + upper_neg_names[-1])

# sizes
size_rank = {}
for size in ("S", "M", "L"):
    part = sorted((m for m in ALL), key=lambda m: float(dsize["blind", size, m]["mean_tardiness"]))
    size_rank[size] = part
assert size_rank["M"][0] == PCE and size_rank["L"][0] == PCE and size_rank["S"].index(PCE) == 2 \
    and set(size_rank["S"][:2]) == {PCET, LLM}, \
    "A5: PCE ranks first on M and L and third on S, behind PCE-T and PCE-T+LLM"
macro("RankS", size_rank["S"].index(PCE) + 1)
macro("SizeSPCE", num(float(dsize["blind", "S", PCE]["mean_tardiness"]), 2))
macro("SizeSBest", num(float(dsize["blind", "S", size_rank["S"][0]]["mean_tardiness"]), 2))
macro("SizeSBestName", NAME[size_rank["S"][0]])
for size in ("S", "M", "L"):
    macro(f"Size{size}DeltaLLM", signed(float(vs_size["blind", size, LLM]["primary_minus_method"]), 2))
assert all(float(vs_size["blind", s, b]["holm_p"]) < 0.05 for s in "SM" for b in ("eoh", "evodr", "Graph-Residual")), \
    "A6: within S and within M, PCE beats EoH, EvoDR and Graph-Residual with Holm p < 0.05 over ten comparisons"

# transfer
torder = sorted(ALL, key=lambda m: tmean[m])
assert all(tmean[PCE] < tmean[b] for b in BASELINES), "A7: on the transfer panel PCE has a lower mean than each baseline"
sig = {b for b in BASELINES if float(trans_vs[b]["holm_p"]) < 0.05}
assert sig == {"Graph-Residual", *RH}, \
    "A8: on the transfer panel PCE beats Graph-Residual and the periodic and rolling-horizon methods with Holm p < 0.05, not EoH, EvoDR or Urgent-ATC"
assert torder.index(PCE) == 2 and set(torder[:2]) == {PCET, PCEU}, \
    "A9: on the transfer panel PCE ranks third, behind PCE-T and PCE-U"
macro("TransferRankPCE", torder.index(PCE) + 1)
tbest = min(BASELINES, key=lambda b: tmean[b])
macro("TBestBaselineName", NAME[tbest])
macro("TBestBaselineMean", num(tmean[tbest], 2))
macro("TRelBest", num(100 * (tmean[tbest] - tmean[PCE]) / tmean[tbest]))
macro("TNSig", len(sig))

# ================================================================ variants of the confirmation rule (ablation)
sm = {(p, m): float(seed_summary[p, m]["mean_tardiness"]) for p in ("blind", "transfer") for m in ARMS}
ssd = {(p, m): float(seed_summary[p, m]["seed_sample_sd"]) for p in ("blind", "transfer") for m in ARMS}
first = defaultdict(dict)
for r in seed_rows:
    if r["study"] == "formal-v4":
        first[r["panel"], r["method"]][int(r["design_seed"])] = float(r["mean_tardiness"])
first_pcet = avg(first["blind", PCET].values())
first_pcet_t = avg(first["transfer", PCET].values())
assert min(ARMS, key=lambda m: sm["blind", m]) == PCE, "A10: PCE has the lowest three-run test mean of the three variants"
c_t, c_u = contrasts[PCET, PCE], contrasts[PCE, PCEU]
assert float(c_t["a_minus_b_minutes"]) > 0 and float(c_t["holm_p"]) < 0.05 and float(c_u["a_minus_b_minutes"]) < 0 \
    and float(c_u["holm_p"]) < 0.05, "A11: both pre-specified contrasts favor PCE with Holm p < 0.05 over two"
per_seed = {(r["method_a"], r["method_b"], int(r["design_seed"])): float(r["a_minus_b_minutes"]) for r in contrast_seeds}
lower_t = sum(per_seed[PCET, PCE, s] > 0 for s in SEEDS)
lower_u = sum(per_seed[PCE, PCEU, s] < 0 for s in SEEDS)
assert lower_t == 2 and lower_u == 3, "A12: per run, PCE is lower than PCE-T in two of three seeds and than PCE-U in all three"
assert abs(first_pcet - sm["blind", PCE]) < 0.1 and sm["blind", PCET] - first_pcet > 1.0, \
    "A13: the first-study runs of PCE-T average within 0.1 min of PCE, more than 1 min below the second-study PCE-T runs"
macro("SeedLowerT", {2: "two", 3: "three"}[lower_t])
macro("SeedLowerU", {2: "two", 3: "three"}[lower_u])
for m in ARMS:
    macro(f"Three{KEY[m]}", num(sm["blind", m], 2))
    macro(f"ThreeSD{KEY[m]}", num(ssd["blind", m], 2))
    macro(f"TThree{KEY[m]}", num(sm["transfer", m], 2))
for key, c in (("T", c_t), ("U", c_u)):
    macro(f"Con{key}Delta", signed(float(c["a_minus_b_minutes"]), 2))
    macro(f"Con{key}AbsDelta", num(abs(float(c["a_minus_b_minutes"])), 2))
    macro(f"Con{key}CI", ci(float(c["ci95_low"]), float(c["ci95_high"]), 2))
    macro(f"Con{key}Holm", pval(float(c["holm_p"])))
    macro(f"Con{key}WTL", f"{c['wins']}/{c['ties']}/{c['losses']}")
macro("ConTPCEWins", c_t["losses"])                 # cases in which PCE (method b) is lower than PCE-T
macro("ConUPCEWins", c_u["wins"])
macro("FirstPCETMean", num(first_pcet, 2))
macro("FirstPCETTransfer", num(first_pcet_t, 2))
macro("FirstPCETGap", num(sm["blind", PCET] - first_pcet, 2))
macro("FirstPCETDeployed", num(float(old_main[PCET]["mean_tardiness_minutes"]), 2))
assert abs(float(old_main[PCET]["mean_tardiness_minutes"]) - mean[PCE]) < 0.1, \
    "A14: the deployed program of the first-study PCE-T is within 0.1 min of the deployed PCE program on the test panel"
macro("FirstPCETDeployedGap", num(float(old_main[PCET]["mean_tardiness_minutes"]) - mean[PCE], 2))
first_changes = [r for r in f4_traj if r["method"] == PCET and r["changed"] == "True"]
first_archive = set().union(*(set(f4_freeze["eligible"][f"{PCET}/{s}"]) for s in SEEDS))


def n_switches(p) -> int:
    return 1 + n_switches(p["then"]) + n_switches(p["else"]) if isinstance(p, dict) and "switch" in p else 0


first_switch = sum(n_switches(f4_freeze["catalog"][k]["evolved"]) > 0 for k in first_archive)

rows = []
# Per-run test means are shown in Fig. ablation (a) and Supplementary Table supp-seeds; admission rules in Fig. 2(b).
for m in ARMS:
    a = arms[m]
    assert any(abs(by_seed["blind", m, s] - mean[m]) < 1e-9 for s in SEEDS), "deployed run must be one of the three"
    name = rf"\textbf{{{NAME[m]}}}" if m == PCE else NAME[m]
    three = rf"\textbf{{{num(sm['blind', m], 2)}}}" if m == PCE else num(sm["blind", m], 2)
    rows.append([name, three, num(ssd["blind", m], 2), num(sm["transfer", m], 2),
                 f"{a['archive']} ({a['archive_with_switch']})", f"{a['incumbent_changes']} ({a['incumbent_changes_h']})"])
first_h_changes = 0
for r in f4_traj:   # incumbent changes of the first-study PCE-T that came from a conditional child (a new top switch)
    if r["method"] == PCET and r["changed"] == "True":
        new, old = f4_freeze["catalog"].get(r["incumbent"]), f4_freeze["catalog"].get(r["previous_program"])
        if new and old and n_switches(new["evolved"]) > n_switches(old["evolved"]):
            first_h_changes += 1
assert any(abs(first["blind", PCET][s] - float(old_main[PCET]["mean_tardiness_minutes"])) < 1e-6 for s in SEEDS)
rows.append([r"PCE-T$^\ast$", num(first_pcet, 2), num(stdev(first["blind", PCET].values()), 2),
             num(first_pcet_t, 2), f"{len(first_archive)} ({first_switch})",
             f"{len(first_changes)} ({first_h_changes})"])
write_table("variants", "@{}lrrrrr@{}",
            ["Variant", "Test", "SD", "Transfer", "Archive", "Changes"], rows,
            groups={3: r"\midrule"})
for m in ARMS:
    a = arms[m]
    macro(f"Archive{KEY[m]}", a["archive"])
    macro(f"ArchiveSwitch{KEY[m]}", a["archive_with_switch"])
    macro(f"Changes{KEY[m]}", a["incumbent_changes"])
    macro(f"ChangesH{KEY[m]}", a["incumbent_changes_h"])
    macro(f"ConfirmedRounds{KEY[m]}", a["u_confirmed"])
    macro(f"EligibleU{KEY[m]}", a["u_eligible"])
    if m != PCEU:
        macro(f"EligibleH{KEY[m]}", a["h_eligible"])
assert int(arms[PCET]["incumbent_changes_h"]) == 0 and int(arms[PCE]["incumbent_changes_h"]) > 0, \
    "A15: no incumbent change of PCE-T came from a conditional child, while some of PCE did"
assert int(arms[PCE]["archive_with_switch"]) > int(arms[PCET]["archive_with_switch"]) > 0 == int(arms[PCEU]["archive_with_switch"]), \
    "A16: the PCE archive holds more programs with switches than the PCE-T archive, and the PCE-U archive holds none"
frozen_sw = [int(arms[PCE][f"frozen_{s}_switches"]) for s in SEEDS]
assert all(x > 0 for x in frozen_sw), "A17: the program frozen from every PCE run contains at least one switch"
macro("FrozenSwitchesPCE", ", ".join(str(x) for x in frozen_sw[:-1]) + f" and {frozen_sw[-1]}")
pairs = {m: int(arms[m]["pairs_compiled"]) for m in (PCE, PCET)}
assert all(int(arms[m]["pairs_then_is_u"]) == pairs[m] > 0 for m in pairs), \
    "A38: in every compiled pair of PCE and PCE-T, the first branch of the conditional child is the whole unconditional child"
macro("PairsPCE", pairs[PCE])
macro("PairsPCET", pairs[PCET])
macro("PairsAll", sum(pairs.values()))
# The size rule of the program language: outside rewrites, both children of an edit use the edited leaf alone exactly
# when the incumbent with the edited leaf and the incumbent together exceed the leaf limit.
leaf_limit = int(arms[PCE]["leaf_limit"])
assert all(int(arms[m]["pairs_leaf_only_by_rule"]) == pairs[m] - int(arms[m]["pairs_rewrite"]) for m in pairs), \
    "A83: outside rewrites, the unconditional child is the edited leaf alone exactly when the incumbent has more than " \
    "half the leaf limit"
leaf_only = int(arms[PCE]["pairs_leaf_only"])
assert int(arms[PCET]["pairs_leaf_only"]) == 0 < leaf_only < pairs[PCE] and arms[PCE]["leaf_only_seeds"] in map(str, SEEDS) \
    and 2 * int(arms[PCE]["leaf_only_min_leaves"]) > leaf_limit, \
    "A83: the size rule replaced the unconditional child by the edited leaf in some pairs of one run of PCE and in no pair of PCE-T"
macro("LeafLimit", leaf_limit)
macro("LeafLimitHalf", {6: "six"}[leaf_limit // 2])
macro("PairsLeafOnly", leaf_only)
macro("PairsLeafOnlyRun", SEED_NAMES[int(arms[PCE]["leaf_only_seeds"])])
macro("PairsLeafOnlyFirst", arms[PCE]["leaf_only_first_round"])
macro("PairsLeafOnlyLast", arms[PCE]["leaf_only_last_round"])
macro("PairsLeafOnlyMinLeaves", arms[PCE]["leaf_only_min_leaves"])
macro("PairsLeafOnlyMaxLeaves", arms[PCE]["leaf_only_max_leaves"])
assert int(arms[PCE]["leaf_only_rounds"]) == int(arms[PCE]["leaf_only_last_round"]) - int(arms[PCE]["leaf_only_first_round"]) + 1, \
    "A83: the rounds with such pairs are consecutive, so the supplement can name them as a range"

# ================================================================ conditional children of PCE (mechanism)
assert mech["method"] == PCE and len(candidates) == mech["confirmed_h"]
beat_i = [r for r in candidates if float(r["pooled_h_minus_i_minutes"]) < -EPS]
both = [r for r in beat_i if float(r["pooled_h_minus_u_minutes"]) < -EPS]
tied = [r for r in beat_i if abs(float(r["pooled_h_minus_u_minutes"])) <= EPS]
worse = [r for r in beat_i if float(r["pooled_h_minus_u_minutes"]) > EPS]
never = [r for r in candidates if abs(float(r["pooled_h_minus_i_minutes"])) <= EPS]
promoted = [r for r in candidates if r["promotion_winner"] == r["h"]]
assert len(beat_i) == mech["better_than_incumbent"] and len(both) == mech["better_than_both"]
assert len(promoted) == mech["incumbent_only_round_winners"] and all(r not in both for r in promoted), \
    "A18: none of the promoted conditional children of PCE had beaten its unconditional twin in confirmation"
assert len(tied) * 2 > len(beat_i) - len(both), \
    "A19: more than half of the admitted conditional children that do not beat their twin tie with it in confirmation"
macro("MechRounds", mech["rounds"])
macro("MechConfirmed", mech["confirmed_h"])
macro("MechBeatInc", len(beat_i))
macro("MechBeatBoth", len(both))
macro("MechIncOnly", len(beat_i) - len(both))
macro("MechTied", len(tied))
macro("MechWorse", len(worse))
macro("MechNeverOn", len(never))
macro("MechPromoted", len(promoted))
macro("MechPromotedTied", sum(abs(float(r["pooled_h_minus_u_minutes"])) <= EPS for r in promoted))
macro("MechPromotedWorse", sum(float(r["pooled_h_minus_u_minutes"]) > EPS for r in promoted))
promoted_h = read_csv(DERIVED / "promoted-h.csv")
assert len(promoted_h) == len(promoted) and {(r["design_seed"], r["generation"]) for r in promoted_h} == \
    {(r["design_seed"], r["generation"]) for r in promoted}
ties = sum(r["tie_break"] == "True" for r in promoted_h)
assert ties * 4 >= 3 * len(promoted_h), \
    "A36: at least three quarters of the promoted conditional children tied with their twin on the promotion cases and won by the tie-break on the program hash"
macro("MechPromotedTieBreak", ties)
macro("MechPromotedStrict", len(promoted_h) - ties)
strict = [r for r in promoted_h if r["tie_break"] != "True"]
assert len(strict) == 2 and all(float(r["promotion_h_minus_u"]) < -EPS < EPS < float(r["confirmation_h_minus_u"]) for r in strict), \
    "A57: the two promoted conditional children that strictly beat their twin on the promotion cases had lost to it in confirmation"
macro("MechStrictRounds", " and ".join(r["generation"] for r in strict))
macro("MechStrictRun", "/".join(sorted({SEED_NAMES[int(r["design_seed"])] for r in strict})))
macro("MechStrictGainMax", num(max(-float(r["promotion_h_minus_u"]) for r in strict), 2))
macro("MechStrictGainMin", num(min(-float(r["promotion_h_minus_u"]) for r in strict), 2))
macro("MechNominated", sum(r["promotion_nominated"] == "True" for r in candidates))
macro("MechPassed", sum(r["promotion_passed"] == "True" for r in candidates))
sel = defaultdict(list)
for r in eligible_h:
    if r["selection_h_minus_u"] != "":
        sel[r["group"]].append(float(r["selection_h_minus_u"]))
still_tied = sum(abs(x) <= EPS for x in sel["tied"])
worse_sel_better = sum(x < -EPS for x in sel["worse"])
assert len(sel["tied"]) == len(tied) and still_tied >= len(tied) - 1, \
    "A20: all but at most one of the tied conditional children also tie with their twin on the selection panel"
assert len(sel["worse"]) == len(worse) and worse_sel_better * 3 >= 2 * len(worse), \
    "A21: at least two thirds of the conditional children that lost to their twin in confirmation beat it on the selection panel"
macro("MechStillTied", still_tied)
macro("MechWorseSelBetter", worse_sel_better)
macro("MechWorseSelBest", num(-min(sel["worse"]), 2))

# What the released selection means say about the twin comparison of the confirmation cases. A pair enters when its
# twin difference in confirmation is not zero and the twin was archived, so that both selection means exist.
tied_off = [x for x in sel["tied"] if abs(x) > EPS]
assert len(tied_off) == len(tied) - still_tied == 1 and tied_off[0] > EPS, \
    "A76: one tied conditional child differs from its twin on the selection panel, and its mean is the higher one"
macro("MechTiedSelOff", num(tied_off[0], 2))
signed_pairs = [r for r in eligible_h if r["selection_h_minus_u"] != "" and abs(float(r["confirmation_h_minus_u"])) > EPS]
sign_kept = sum(float(r["confirmation_h_minus_u"]) * float(r["selection_h_minus_u"]) > 0 for r in signed_pairs)
won_archived = [r for r in signed_pairs if r["group"] == "better"]
assert len(signed_pairs) == len(worse) + len(won_archived) and len(won_archived) == 1 \
    and float(won_archived[0]["selection_h_minus_u"]) > EPS and sign_kept * 2 < len(signed_pairs), \
    "A76: fewer than half of the pairs with a nonzero twin difference in confirmation keep its sign on the selection panel, " \
    "and the one child that beat its twin in confirmation and whose twin was archived has the higher selection mean"
macro("MechSignPairs", len(signed_pairs))
macro("MechSignKept", sign_kept)
reversed_h = [r for r in eligible_h if r["group"] == "worse" and float(r["selection_h_minus_u"]) < -EPS]
assert len(reversed_h) == worse_sel_better
rev_runs = defaultdict(int)
for r in reversed_h:
    rev_runs[SEED_NAMES[int(r["design_seed"])]] += 1
rev_top = max(rev_runs, key=rev_runs.get)
assert len(rev_runs) == 2 and rev_runs[rev_top] == len(reversed_h) - 1, \
    "A77: all but one of the conditional children that reverse the twin comparison on the selection panel come from one run"
macro("MechRevTopRun", rev_top)
macro("MechRevTopCount", rev_runs[rev_top])
macro("MechRevOtherRun", next(k for k in rev_runs if k != rev_top))
macro("MechRevNoneRun", "/".join(sorted(set(SEED_NAMES.values()) - set(rev_runs))))


def to_incumbent(r: dict, who: str) -> float:
    """Selection mean of a child minus that of the incumbent it was compared with."""
    return float(r[f"selection_{who}"]) - float(r["selection_incumbent"])


rev_harm = [r for r in reversed_h if to_incumbent(r, "u") > EPS]       # the unconditional twin is worse than the incumbent
rev_gain = [r for r in reversed_h if r not in rev_harm]
assert len(rev_harm) > len(rev_gain) > 0 and all(abs(to_incumbent(r, "h")) < 0.25 for r in rev_harm) \
    and all(to_incumbent(r, "u") > 0.4 for r in rev_harm), \
    "A78: in most reversals the unconditional twin has a selection mean more than 0.4 min above that of the incumbent, " \
    "while the conditional child stays within 0.25 min of the incumbent"
assert all(to_incumbent(r, "h") < to_incumbent(r, "u") < -EPS for r in rev_gain), \
    "A78: in the other reversals both children have a lower selection mean than the incumbent"
macro("MechRevHarm", len(rev_harm))
macro("MechRevHarmUMin", num(min(to_incumbent(r, "u") for r in rev_harm), 2))
macro("MechRevHarmUMax", num(max(to_incumbent(r, "u") for r in rev_harm), 2))
macro("MechRevHarmHMin", signed(min(to_incumbent(r, "h") for r in rev_harm), 2))
macro("MechRevHarmHMax", signed(max(to_incumbent(r, "h") for r in rev_harm), 2))
macro("MechRevGain", len(rev_gain))
macro("MechRevGainMin", num(min(-float(r["selection_h_minus_u"]) for r in rev_gain), 2))
macro("MechRevGainMax", num(max(-float(r["selection_h_minus_u"]) for r in rev_gain), 2))
assert any(r["h"] == deployment["solver"] for r in reversed_h), \
    "A79: the deployed program is one of the conditional children that lost to its twin in confirmation and has the lower selection mean"


def linear(expr: str) -> dict:
    """Coefficients of a condition that is written as a signed sum of state features."""
    out, sign = defaultdict(int), 1
    for token in expr.split():
        if token in ("+", "-"):
            sign = 1 if token == "+" else -1
        else:
            assert token.isidentifier(), f"a condition is a signed sum of features: {expr}"
            out[token] += sign
    return {k: v for k, v in out.items() if v}


# Several pairs can add one and the same condition, so the pairs are not independent pieces of evidence.
by_condition = defaultdict(list)
for r in eligible_h:
    if r["group"] == "worse":
        by_condition[frozenset(linear(r["condition"]).items())].append(r)
shared = [g for g in by_condition.values() if len(g) > 1]
root_condition = linear(deployment["descriptor"]["evolved"]["switch"])
assert len(shared) == 1 and len({r["design_seed"] for r in shared[0]}) == 1 and all(r in reversed_h for r in shared[0]) \
    and linear(shared[0][0]["condition"]) == {k: -v for k, v in root_condition.items()}, \
    "A82: several of the conditional children that lost to their twin, all from one run, add one and the same condition, " \
    "the negation of the root condition of the deployed program, and each of them reverses on the selection panel"
rev_conditions = {frozenset(linear(r["condition"]).items()) for r in reversed_h}
assert len(rev_conditions) == len(reversed_h) - len(shared[0]) + 1 < len(reversed_h), \
    "A82: the reversals carry fewer distinct conditions than there are reversals"
shared_rounds = sorted(int(r["generation"]) for r in shared[0])
macro("MechWorseConditions", len(by_condition))
macro("MechRevConditions", len(rev_conditions))
macro("MechSharedPairs", len(shared_rounds))
macro("MechSharedRounds", ", ".join(map(str, shared_rounds[:-1])) + f" and {shared_rounds[-1]}")
macro("MechSharedRun", SEED_NAMES[int(shared[0][0]["design_seed"])])
# The same condition among all admitted conditional children: it also heads children that beat their twin.
shared_key = linear(shared[0][0]["condition"])


def is_shared(expr: str) -> bool:
    """Whether a condition is the shared signed sum of features; other forms of condition never are."""
    return all(t in "+-" or t.isidentifier() for t in expr.split()) and linear(expr) == shared_key


shared_all = [r for r in eligible_h if is_shared(r["condition"])]
shared_other = sorted(int(r["generation"]) for r in shared_all if r not in shared[0])
assert len({r["design_seed"] for r in shared_all}) == 1 and len(shared_other) == 2 \
    and all(r["group"] == "better" for r in shared_all if r not in shared[0]), \
    "A82: the shared condition also heads two admitted children of the same run that beat their twin in confirmation"
macro("MechSharedAdmitted", len(shared_all))
macro("MechSharedOtherRounds", " and ".join(map(str, shared_other)))
for m, key in ((PCET, "PCET"),):
    a = arms[m]
    macro(f"MechBeatInc{key}", a["h_beat_incumbent"])
    macro(f"MechBeatBoth{key}", a["h_beat_both"])
    macro(f"MechConfirmed{key}", a["h_confirmed"])

# lineage of the deployed program
origin = mech["deployment_origins"][0]
assert origin["h"] == deployment["solver"] == paper["solver"] and origin["beats_incumbent"] and not origin["beats_matched_u"]
assert origin["selection_h_minutes"] < origin["selection_u_minutes"] and not origin["promotion_passed"] \
    and origin["retained_in_pool"], \
    "A22: the deployed program entered the population as an eligible conditional child, lost its promotion and won the selection panel against its twin"
assert len(lineage) == 3 and all(float(r["confirmation_h_minus_u"]) >= 0 for r in lineage), \
    "A23: each of the three switch conditions of the deployed program entered through a conditional child that did not beat its twin"
lin = sorted(lineage, key=lambda r: int(r["generation"]))
assert float(lin[0]["promotion_h_minus_u"]) == 0 == float(lin[1]["promotion_h_minus_u"]) \
    and float(lin[2]["promotion_h_minus_u"]) > 0 and float(lin[2]["promotion_h_minus_i"]) > 0, \
    "A37: the first two switch conditions of the deployed program reached the incumbent through promotion ties with their twins, and the child that added the third lost its promotion"
macro("DeployedPromTwin", num(float(lin[2]["promotion_h_minus_u"]), 2))
macro("DeployedPromInc", num(float(lin[2]["promotion_h_minus_i"]), 2))
macro("DeployedSeed", SEED_NAMES[int(origin["design_seed"])])
macro("DeployedRound", origin["generation"])
macro("DeployedConfDelta", num(-float(origin["pooled_h_minus_i_minutes"]), 2))
macro("DeployedTwinDelta", num(float(origin["pooled_h_minus_u_minutes"]), 2))
macro("DeployedSelH", num(float(origin["selection_h_minutes"]), 2))
macro("DeployedSelU", num(float(origin["selection_u_minutes"]), 2))
for word, r in zip(("One", "Two", "Three"), lin):
    macro(f"Lineage{word}Round", r["generation"])
    macro(f"Lineage{word}Twin", num(float(r["confirmation_h_minus_u"]), 2))
OPERATOR = {"local": "local", "crossover": "crossover", "rewrite": "rewrite", "transfer": "transfer", "explore": "exploration"}
lineage_keys = {(r["design_seed"], r["generation"]) for r in lineage}
rows = []
for r in sorted(promoted_h, key=lambda r: (int(r["design_seed"]), int(r["generation"]))):
    mark = r"$^\dagger$" if (r["design_seed"], r["generation"]) in lineage_keys else ""
    rows.append([SEED_NAMES[int(r["design_seed"])], r["generation"] + mark, OPERATOR[r["operator"]],
                 signed(float(r["confirmation_h_minus_i"]), 2), signed(float(r["confirmation_h_minus_u"]), 2),
                 signed(float(r["promotion_h_minus_i"]), 2), signed(float(r["promotion_h_minus_u"]), 2),
                 "tie" if r["tie_break"] == "True" else "win"])
assert lin[2]["promoted"] == "False" and lin[2]["eligible"] == "True" and lin[2]["h"] == deployment["solver"]
rows.append([SEED_NAMES[int(lin[2]["design_seed"])], lin[2]["generation"] + r"$^\dagger$", OPERATOR[lin[2]["operator"]],
             signed(float(lin[2]["confirmation_h_minus_i"]), 2), signed(float(lin[2]["confirmation_h_minus_u"]), 2),
             signed(float(lin[2]["promotion_h_minus_i"]), 2), signed(float(lin[2]["promotion_h_minus_u"]), 2), "lost"])
assert sum("dagger" in r[1] for r in rows) == 3, "the three lineage rounds of the deployed program are marked"
write_table("promoted", "@{}clrrrrrl@{}",
            ["Run", "Round", "Slot", r"$P^\star$", r"$P^{\mathrm{u}}$", r"$P^\star$", r"$P^{\mathrm{u}}$", "Outcome"], rows,
            groups={len(rows) - 1: r"\midrule"},
            head=[r"& & & \multicolumn{2}{c}{Confirmation $\Delta$ to} & \multicolumn{2}{c}{Promotion $\Delta$ to} & \\",
                  r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}"])
macro("ProgSwitches", structure["switches"])
macro("ProgLeaves", structure["leaves"])
macro("ProgConditions", len(structure["conditions"]))

tree = deployment["descriptor"]["evolved"]
g_expr = "queue + transit - late"
assert tree["switch"] == f"{g_expr} - urgent" and tree["then"]["switch"] == "transit + queue - late" \
    and tree["then"]["then"]["switch"] == "route_spread + transit + queue - late", \
    "A24: the deployed program switches on g - urgent, g and g + route_spread with g = queue + transit - late"


def leaf_at(path: str) -> dict:
    node = tree
    for step in path:
        node = node["then" if step == "1" else "else"]
    assert "switch" not in node
    return node


# With g = queue + transit - late, c1 = g - urgent, c2 = g and c3 = g + route_spread. Since urgent >= 0, c1 > 0
# implies c2 > 0, and since route_spread >= 1 and late <= 1, c3 >= queue + transit >= 0, with c3 = 0 only when the
# queue is empty, no resource moves, every open order is late and every route is balanced.
regimes = {"heavy": leaf_at("111"), "moderate": leaf_at("011"), "light": leaf_at("001"), "dead": leaf_at("000")}
assert leaf_at("011") == leaf_at("011") and leaf_at("101") == regimes["light"] and leaf_at("110") == regimes["dead"], \
    "the leaves of the deployed program repeat as derived"
for k, leaf in regimes.items():
    assert leaf["gate"] == "1" and leaf["layout"] == "z" and leaf["dispatch"] == "atc" and leaf["margin"] == 0.05 \
        and leaf["projection"]["arrivals"] == 0 and not leaf["pairs"], \
        "A25: every leaf relocates at every event, prices by z, dispatches by ATC with margin 0.05 and no anticipated arrivals"
for k, label in (("heavy", "Heavy"), ("moderate", "Moderate"), ("light", "Light"), ("dead", "Dead")):
    leaf = regimes[k]
    macro(f"Prog{label}Width", leaf["width"])
    macro(f"Prog{label}Starts", leaf["projection"]["starts"])
    macro(f"Prog{label}Buffer", f"{leaf['projection']['buffer']:g}")
assert regimes["heavy"]["projection"]["starts"] >= regimes["moderate"]["projection"]["starts"] > regimes["light"]["projection"]["starts"] \
    and regimes["heavy"]["width"] > regimes["moderate"]["width"] == regimes["light"]["width"], \
    "A26: the deployed program tries more starts and wider relocation neighborhoods as g rises"



def active(p):
    """The leaf on the first branch of a program."""
    return active(p["then"]) if "switch" in p else p


def with_active(p, leaf):
    return {**p, "then": with_active(p["then"], leaf)} if "switch" in p else leaf


# The deployed program is switch(c1, U, P) with U its unconditional twin and P the incumbent of its round, and U is P
# with an edited active leaf. Where c1 > 0 it runs U. Where c1 <= 0 it runs P, which chooses the leaf of U unless the
# active leaf is reached, that is, unless c2 > 0 (c2 > 0 implies c3 > 0). The two programs therefore prescribe
# different decisions only for c1 <= 0 < c2, the moderate regime, where the twin runs the heavy-congestion leaf.
twin_tree = read_json(ABL / "freeze.json")["catalog"][next(
    r["matched_u"] for r in eligible_h if r["h"] == deployment["solver"])]["evolved"]
assert tree["then"] == twin_tree == with_active(tree["else"], regimes["heavy"]) and active(tree["else"]) == regimes["moderate"] \
    and regimes["moderate"] != regimes["heavy"], \
    "A85: the deployed program and its unconditional twin prescribe different decisions only in moderate congestion, " \
    "where the twin runs the heavy-congestion leaf"

# ================================================================ replay of conditional children and their twins
# paper_assets/scripts/twin_replay.py simulated the conditional children of PCE that beat the incumbent but lost to
# their unconditional twin on the confirmation cases, and these twins, once more: on the confirmation cases of their
# round, on the selection panel and on the diagnostic panel. The analysis was designed after the selection means of
# these programs were known, so it is exploratory. TWIN_PARTIAL=1 skips the completeness checks while the replay is
# still running; no table or macro of such a run may be committed.
TWIN_PARTIAL = os.environ.get("TWIN_PARTIAL") == "1"
twin_rows = read_csv(DERIVED / "twin-replay.csv")
twin = {(r["pair"], r["panel"], r["scope"]): r for r in read_csv(DERIVED / "twin-summary.csv")}
three = {(r["pair"], r["panel"], r["scope"], r["role"]): r for r in read_csv(DERIVED / "twin-threeway.csv")}
regime = {(r["panel"], r["scope"]): r for r in read_csv(DERIVED / "twin-regimes.csv")}
worse_h = sorted((r for r in eligible_h if r["group"] == "worse"), key=lambda r: (int(r["design_seed"]), int(r["generation"])))
assert len(worse_h) == len(worse)
pair_of = {r["h"]: f"{SEED_NAMES[int(r['design_seed'])]}/{r['generation']}" for r in worse_h}
n_diag = 36
twin_cases = PHASES["a"] + PHASES["b"] + paper["selection_cases"] + n_diag
if not TWIN_PARTIAL:
    assert len(twin_rows) == 2 * len(worse_h) * twin_cases and len({(r["program"], r["case"]) for r in twin_rows}) == len(twin_rows), \
        "A80: every program of the replay has one row for each of its confirmation, selection and diagnostic cases"
    assert all(r["reproduced"] == "1" for r in twin_rows if r["panel"] != "diagnostic"), \
        "A80: the replay reproduces every recorded confirmation score and every released selection mean"
    for r in worse_h:
        t, c = twin[pair_of[r["h"]], "selection", "all"], twin[pair_of[r["h"]], "confirmation", "all"]
        assert abs(float(t["mean_h"]) - float(r["selection_h"])) <= EPS and abs(float(t["mean_u"]) - float(r["selection_u"])) <= EPS \
            and abs(float(c["h_minus_u"]) - float(r["confirmation_h_minus_u"])) <= 1e-6 \
            and int(t["cases"]) == paper["selection_cases"] and int(c["cases"]) == PHASES["a"] + PHASES["b"], \
            "A80: the replayed means of a pair equal the released selection means and the recorded confirmation difference"
macro("TwinPrograms", 2 * len(worse_h))
macro("TwinEpisodes", thousands(len(twin_rows)))


def twin_stat(r: dict, panel: str, field: str, scope: str = "all") -> float:
    return float(twin[pair_of[r["h"]], panel, scope][field])


def side(r: dict, panel: str) -> int:
    """-1 if the 95% interval of the twin difference lies below zero, 1 if it lies above zero, 0 if it holds zero."""
    lo, hi = twin_stat(r, panel, "ci95_low"), twin_stat(r, panel, "ci95_high")
    return -1 if hi < 0 else (1 if lo > 0 else 0)


def pair_mark(r: dict) -> str:
    """A dagger for the pairs that added one and the same condition and a star for the deployed program, as in
    Fig. 5(b), and a double dagger for a pair whose unconditional twin is the edited leaf alone (size rule, A83)."""
    marks = [m for m, on in ((r"\dagger", r in shared[0]), (r"\ddagger", r["u_leaf_only"] == "True"),
                             (r"\star", r["h"] == deployment["solver"])) if on]
    return f"$^{{{''.join(marks)}}}$" if marks else ""


def fine(*values: float) -> int:
    """Decimals of a twin difference and its interval: two, or three when all values are below 0.05 min in size or
    when a nonzero value would be printed as 0.00, so that an interval that excludes zero is not printed as one
    that touches it."""
    return 3 if max(abs(v) for v in values) < 0.05 or any(0 < abs(v) < 0.005 for v in values) else 2


# Pairs of the replay in which the size rule made the unconditional twin the edited leaf alone.
twin_leaf_only = [r for r in worse_h if r["u_leaf_only"] == "True"]
assert twin_leaf_only and all(r in shared[0] and r in reversed_h for r in twin_leaf_only) \
    and all(r["u_leaf_only"] == "False" for r in worse_h if r not in shared[0]), \
    "A83: among the replayed pairs, the unconditional twin is the edited leaf alone only in pairs that added the shared " \
    "condition, and each of them reverses on the selection panel"
leaf_only_rounds = [r["generation"] for r in twin_leaf_only]
assert len(leaf_only_rounds) == 2 and len({r["design_seed"] for r in twin_leaf_only}) == 1
macro("TwinLeafOnly", len(twin_leaf_only))
macro("TwinLeafOnlyRounds", " and ".join(leaf_only_rounds))
macro("TwinLeafOnlyLeaves", " and ".join(r["incumbent_leaves"] for r in twin_leaf_only))
macro("MechLeafOnlyAdmitted", sum(r["u_leaf_only"] == "True" for r in eligible_h))


sel_side = {r["h"]: side(r, "selection") for r in worse_h}
macro("TwinSelBelow", sum(v < 0 for v in sel_side.values()))
macro("TwinSelCover", sum(v == 0 for v in sel_side.values()))
macro("TwinSelAbove", sum(v > 0 for v in sel_side.values()))
holm = {r["h"]: twin_stat(r, "selection", "holm_p") for r in worse_h}
macro("TwinHolmSig", sum(v < 0.05 for v in holm.values()))
macro("TwinHolmMin", pval(min(holm.values())))
diag_lower = [r for r in worse_h if twin_stat(r, "diagnostic", "h_minus_u") < -EPS]
macro("TwinDiagLower", len(diag_lower))
macro("TwinDiagBelow", sum(side(r, "diagnostic") < 0 for r in worse_h))
macro("TwinDiagAbove", sum(side(r, "diagnostic") > 0 for r in worse_h))
macro("TwinRevDiagLower", sum(r in diag_lower for r in reversed_h))

# What the text states about the intervals of the twin difference (A87). The manuscript names the pairs below and
# above zero, so these statements are pinned here and fail if the complete replay says otherwise.
sel_below = [r for r in worse_h if sel_side[r["h"]] < 0]
sel_above = [r for r in worse_h if sel_side[r["h"]] > 0]
rev_cover = [r for r in reversed_h if sel_side[r["h"]] == 0]
holm_sig = [r for r in worse_h if holm[r["h"]] < 0.05]
deployed_twin = next(r for r in worse_h if r["h"] == deployment["solver"])
if not TWIN_PARTIAL:
    assert sel_below and all(r in shared[0] and r in reversed_h for r in sel_below) and len(sel_below) < len(shared[0]) \
        and len({r["design_seed"] for r in sel_below}) == 1, \
        "A87: the pairs whose selection interval lies below zero are some, not all, of the pairs with the shared condition"
    assert len(sel_below) + len(rev_cover) == len(reversed_h) and deployed_twin in rev_cover, \
        "A87: the interval of every other reversal holds zero, that of the deployed program among them"
    assert len(sel_above) == 1 and sel_above[0] not in reversed_h and abs(twin_stat(sel_above[0], "selection", "h_minus_u")) < 0.01, \
        "A87: one pair lies above zero, by less than 0.01 min"
    first = min(sel_below, key=lambda r: twin_stat(r, "selection", "h_minus_u"))
    assert first == sel_below[0] and {r["h"] for r in holm_sig} == {first["h"], sel_above[0]["h"]}, \
        "A87: after Holm's adjustment, the first pair below zero, which has the largest difference, and the pair above zero stay significant"
    assert side(deployed_twin, "diagnostic") == 0, \
        "A87: the diagnostic interval of the deployed program and its twin holds zero"
macro("TwinRevCover", len(rev_cover))
macro("TwinSelBelowRun", SEED_NAMES[int(sel_below[0]["design_seed"])] if sel_below else "--")
macro("TwinSelBelowRounds", " and ".join(r["generation"] for r in sel_below) or "--")
macro("TwinSelBelowDeltas", " and ".join(signed(twin_stat(r, "selection", "h_minus_u"), 2) for r in sel_below) or "--")
macro("TwinSelBelowHolmP", pval(holm[sel_below[0]["h"]]) if sel_below else "--")
macro("TwinSelBelowHolmKept", sum(r in holm_sig for r in sel_below))
macro("TwinSelAboveRun", SEED_NAMES[int(sel_above[0]["design_seed"])] if sel_above else "--")
macro("TwinSelAboveRound", sel_above[0]["generation"] if sel_above else "--")
macro("TwinSelAboveDelta", num(twin_stat(sel_above[0], "selection", "h_minus_u"), 3) if sel_above else "--")

# What the text states about the diagnostic panel (A89). It names the pairs whose interval lies below zero there and
# bounds the differences of those above zero, so these statements are pinned as well.
diag_below = [r for r in worse_h if side(r, "diagnostic") < 0]
diag_above = [r for r in worse_h if side(r, "diagnostic") > 0]
diag_above_bound = -(-max((abs(twin_stat(r, "diagnostic", "h_minus_u")) for r in diag_above), default=0.0) // 0.01) / 100
if not TWIN_PARTIAL:
    assert all(abs(twin_stat(r, p, "h_minus_u")) > EPS for r in worse_h for p in ("selection", "diagnostic")) \
        and all((twin_stat(r, "selection", "h_minus_u") < 0) == (twin_stat(r, "diagnostic", "h_minus_u") < 0) for r in worse_h), \
        "A89: on the diagnostic panel, every twin difference has the sign that it has on the selection panel"
    assert diag_below and all(r in shared[0] for r in diag_below) and len({r["design_seed"] for r in diag_below}) == 1 \
        and [r for r in sel_below if r in diag_below] == sel_below[:1], \
        "A89: the pairs whose diagnostic interval lies below zero carry the shared condition, and only the first pair " \
        "lies below zero on both panels"
    assert diag_above and all(r not in reversed_h for r in diag_above) and sel_above[0] in diag_above \
        and all(abs(twin_stat(r, "diagnostic", "h_minus_u")) < diag_above_bound for r in diag_above) and diag_above_bound <= 0.05, \
        "A89: the pairs whose diagnostic interval lies above zero are not reversals, the pair above zero on the " \
        "selection panel among them, and they differ by less than 0.05 min"
macro("TwinDiagBelowRun", SEED_NAMES[int(diag_below[0]["design_seed"])] if diag_below else "--")
macro("TwinDiagBelowRounds", " and ".join(r["generation"] for r in diag_below) or "--")
macro("TwinDiagAboveBound", f"{diag_above_bound:.2f}" if diag_above else "--")
macro("TwinDiagAbovePairs", " and ".join(f"round {r['generation']} of run {SEED_NAMES[int(r['design_seed'])]}"
                                         for r in diag_above) or "--")
macro("TwinBothBelowRound", next((r["generation"] for r in sel_below if r in diag_below), "--"))
PAIR_WORD ={"A/2": "ATwo", "A/11": "AEleven", "A/14": "AFourteen", "A/18": "AEighteen", "A/22": "ATwentyTwo",
             "A/29": "ATwentyNine", "B/10": "BTen", "B/11": "BEleven", "C/26": "CTwentySix"}
assert set(PAIR_WORD) == set(pair_of.values())
twin_table = []
for r in worse_h:
    name = pair_of[r["h"]]
    t, d, c = twin[name, "selection", "all"], twin[name, "diagnostic", "all"], twin[name, "confirmation", "all"]
    word = PAIR_WORD[name]
    ts, ds = [float(t[k]) for k in ("h_minus_u", "ci95_low", "ci95_high")], [float(d[k]) for k in ("h_minus_u", "ci95_low", "ci95_high")]
    macro(f"TwinSel{word}", signed(ts[0], fine(*ts)))
    macro(f"TwinSelCI{word}", ci(ts[1], ts[2], fine(*ts)))
    macro(f"TwinDiag{word}", signed(ds[0], fine(*ds)))
    macro(f"TwinDiagCI{word}", ci(ds[1], ds[2], fine(*ds)))
    macro(f"TwinOnConf{word}", num(float(c["on_pct"]), 0))
    macro(f"TwinOnSel{word}", num(float(t["on_pct"]), 0))
    cond = " ".join(rf"\mathit{{{w.replace('_', r'\_')}}}" if w.isidentifier() else w for w in r["condition"].split())
    outcome = {"h": "child", "u": "twin", "other": "another child", "unchanged": "none"}[r["promotion_outcome"]]
    twin_table.append([name + pair_mark(r), f"${cond}$", signed(float(c["h_minus_u"]), fine(float(c["h_minus_u"]))),
                       signed(ts[0], fine(*ts)), ci(ts[1], ts[2], fine(*ts)),
                       pval(float(t["holm_p"])), f"{t['wins']}/{t['ties']}/{t['losses']}",
                       signed(ds[0], fine(*ds)), ci(ds[1], ds[2], fine(*ds)),
                       num(float(c["on_pct"]), 0), num(float(t["on_pct"]), 0), outcome])
write_table("supp-twins", "@{}llr" + "rcrc" + "rc" + "rr" + "l@{}",
            ["Pair", "New condition", r"$\Delta$", r"$\Delta$", r"95\% CI", r"$p_{\mathrm{Holm}}$", "W/T/L",
             r"$\Delta$", r"95\% CI", "Conf.", "Sel.", "Promoted"], twin_table,
            head=[r"& & Conf. & \multicolumn{4}{c}{Selection panel} & \multicolumn{2}{c}{Diagnostic panel} & "
                  r"\multicolumn{2}{c}{On (\%)} & \\",
                  r"\cmidrule(lr){3-3}\cmidrule(lr){4-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}"])



def cell(key: tuple, field: str, nd: int, fmt=num) -> str:
    """A value of the replay summary, or a dash while the replay has not reached that part (TWIN_PARTIAL)."""
    r = twin.get(key)
    return fmt(float(r[field]), nd) if r is not None and r[field] != "" else "--"


# by size: twin difference and share of decisions with the new condition on; schedule statistics of both programs
size_table = []
for r in worse_h:
    name = pair_of[r["h"]]
    key = (name, "selection", "all")
    size_table.append([name + pair_mark(r), *(cell((name, "selection", z), "h_minus_u", 2, signed) for z in "SML"),
                       cell((name, "confirmation", "all"), "on_pct", 0), *(cell((name, "selection", z), "on_pct", 0) for z in "SML"),
                       cell(key, "moves_per_order_h", 2), cell(key, "moves_per_order_u", 2),
                       cell(key, "hr_pct_h", 1), cell(key, "hr_pct_u", 1), cell(key, "tardy_pct_h", 1), cell(key, "tardy_pct_u", 1)])
write_table("supp-twins-size", "@{}l" + "rrr" + "rrrr" + "rr" * 3 + "@{}",
            ["Pair", "S", "M", "L", "Conf.", "S", "M", "L", "Child", "Twin", "Child", "Twin", "Child", "Twin"], size_table,
            head=[r"& \multicolumn{3}{c}{Selection $\Delta$ by size} & \multicolumn{4}{c}{On (\%)} & "
                  r"\multicolumn{2}{c}{Moves per order} & \multicolumn{2}{c}{Mode HR (\%)} & \multicolumn{2}{c}{Tardy orders (\%)} \\",
                  r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}\cmidrule(l){13-14}"])

# the pairs whose incumbent is itself a replayed program: child and twin against the incumbent they were compared with
three_pairs = sorted({k[0] for k in three if k[1:3] == ("selection", "all")}, key=lambda n: (n[0], int(n[2:])))
assert set(three_pairs) <= set(pair_of.values()) and {k[3] for k in three} == {"h", "u"}
three_table = []
for name in three_pairs:
    h, u = three[name, "selection", "all", "h"], three[name, "selection", "all", "u"]
    three_table.append([name + pair_mark(next(r for r in worse_h if pair_of[r["h"]] == name)),
                        signed(float(h["minus_incumbent"]), 2), ci(float(h["ci95_low"]), float(h["ci95_high"]), 2),
                        f"{h['wins']}/{h['ties']}/{h['losses']}",
                        signed(float(u["minus_incumbent"]), 2), ci(float(u["ci95_low"]), float(u["ci95_high"]), 2),
                        f"{u['wins']}/{u['ties']}/{u['losses']}"])
write_table("supp-twins-three", "@{}l" + "rcc" * 2 + "@{}",
            ["Pair", r"$\Delta$", r"95\% CI", "W/T/L", r"$\Delta$", r"95\% CI", "W/T/L"], three_table,
            head=[r"& \multicolumn{3}{c}{Child $-$ incumbent} & \multicolumn{3}{c}{Twin $-$ incumbent} \\",
                  r"\cmidrule(lr){2-4}\cmidrule(l){5-7}"])
macro("TwinThreePairs", len(three_pairs))

# Ranges for the text of the supplement: the pairs with the shared condition, the deployed pair and the schedules.
def twin_val(name: str, panel: str, scope: str, field: str):
    r = twin.get((name, panel, scope))
    return float(r[field]) if r is not None and r[field] != "" else None


def span_macros(prefix: str, values: list, nd: int, fmt=signed) -> None:
    """Smallest and largest of the values, or dashes while the replay has not reached them (TWIN_PARTIAL)."""
    done = all(v is not None for v in values)
    macro(prefix + "Min", fmt(min(values), nd) if done else "--")
    macro(prefix + "Max", fmt(max(values), nd) if done else "--")


shared_names = [pair_of[r["h"]] for r in sorted(shared[0], key=lambda r: int(r["generation"]))]
other_names = [n for n in pair_of.values() if n not in shared_names]
deployed_name = next(pair_of[r["h"]] for r in worse_h if r["h"] == deployment["solver"])
for z in "SML":
    span_macros(f"TwinSharedSel{z}", [twin_val(n, "selection", z, "h_minus_u") for n in shared_names], 2)
    span_macros(f"TwinSharedOn{z}", [twin_val(n, "selection", z, "on_pct") for n in shared_names], 0, num)
    v = twin_val(deployed_name, "selection", z, "h_minus_u")
    macro(f"TwinDeployedSel{z}", signed(v, 2) if v is not None else "--")
span_macros("TwinSharedOnConf", [twin_val(n, "confirmation", "all", "on_pct") for n in shared_names], 0, num)


def share_range(values: list) -> str:
    """A range of shares in percent for running text, or one value when the rounded ends agree."""
    lo, hi = num(min(values), 0), num(max(values), 0)
    return rf"{lo}\%" if lo == hi else rf"{lo}\% to {hi}\%"


# The shared condition was on far less often on the full-size cases than on the confirmation cases of its rounds.
shared_on_conf = [twin_val(n, "confirmation", "all", "on_pct") for n in shared_names]
shared_on_sel = [twin_val(n, "selection", "all", "on_pct") for n in shared_names]
assert min(shared_on_conf) - max(shared_on_sel) > 15, \
    "A88: for every pair with the shared condition, the share of decisions with the condition on is more than 15 " \
    "points lower on the selection panel than the lowest share on the confirmation cases"
macro("TwinSharedOnConfRange", share_range(shared_on_conf))
macro("TwinSharedOnSelRange", share_range(shared_on_sel))
for z in "SML":
    by_size = [twin_val(n, "selection", z, "on_pct") for n in shared_names]
    macro(f"TwinSharedOn{z}Range", share_range(by_size) if all(v is not None for v in by_size) else "--")
span_macros("TwinThreeH", [float(three[n, "selection", "all", "h"]["minus_incumbent"]) for n in three_pairs], 2)
span_macros("TwinThreeU", [float(three[n, "selection", "all", "u"]["minus_incumbent"]) for n in three_pairs], 2)
assert set(three_pairs) == set(shared_names), "the pairs with a replayed incumbent are those with the shared condition"
assert all(float(three[n, "selection", "all", "u"]["minus_incumbent"]) > EPS for n in three_pairs), \
    "A86: on the selection panel, the twin of every pair with the shared condition has a higher mean than the incumbent of its round"
gap = lambda n, f: abs(twin_val(n, "selection", "all", f + "_h") - twin_val(n, "selection", "all", f + "_u"))
macro("TwinMovesGapMax", num(max(gap(n, "moves_per_order") for n in pair_of.values()), 2))
macro("TwinHRGapMax", num(max(gap(n, "hr_pct") for n in pair_of.values()), 1))
macro("TwinTardyGapOtherMax", num(max(gap(n, "tardy_pct") for n in other_names), 1))
span_macros("TwinTardySharedH", [twin_val(n, "selection", "all", "tardy_pct_h") for n in shared_names], 1, num)
span_macros("TwinTardySharedU", [twin_val(n, "selection", "all", "tardy_pct_u") for n in shared_names], 1, num)

# What the edit behind each replayed pair changes in the active leaf of its incumbent (from the round records).
EDIT_LABEL = {"width": "neighbor width", "projection.starts": "trial starts", "projection.buffer": "buffer",
              "projection.arrivals": "anticipated arrivals", "margin": "margin", "layout": "layout expression",
              "dispatch": "dispatch expression", "gate": "gate", "pairs": "pairs"}
EDIT_ORDER = ["generators", "width", "pairs", "projection.arrivals", "projection.starts", "projection.buffer", "layout",
              "dispatch", "gate", "margin"]


def edit_text(r: dict) -> str:
    e = json.loads(r["edit"])
    if any(k.startswith("calendar.") for k in e):
        assert all(old is None for k, (old, _) in e.items() if k.startswith(("calendar.", "base.")))
        return "calendar leaf in place of the planning leaf"
    assert set(e) <= set(EDIT_ORDER) and all(None not in v for v in e.values()), f"unexpected edit: {e}"
    parts = []
    for k in EDIT_ORDER:
        if k not in e:
            continue
        old, new = e[k]
        if k == "generators":
            more, less = [g for g in new if g not in old], [g for g in old if g not in new]
            parts += ["generators " + " and ".join(x for x in (
                "plus " + ", ".join(g.replace("_", " ") for g in more) if more else "",
                "minus " + ", ".join(g.replace("_", " ") for g in less) if less else "") if x)]
        else:
            show = (lambda v: f"{v:g}") if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (old, new)) \
                else (lambda v: rf"\texttt{{{v}}}")
            parts.append(rf"{EDIT_LABEL[k]} {show(old)}\,$\to$\,{show(new)}")
    return ", ".join(parts)


edit_table = [[pair_of[r["h"]] + pair_mark(r), OPERATOR[r["operator"]], r["incumbent_leaves"], r["u_leaves"], edit_text(r)]
              for r in worse_h]
write_table("supp-twins-edits", "@{}llrr" + r">{\raggedright\arraybackslash}p{84mm}" + "@{}",
            ["Pair", "Slot", "Incumbent", "Twin", "Change of the active leaf"], edit_table,
            head=[r"& & \multicolumn{2}{c}{Leaves} & \\", r"\cmidrule(lr){3-4}"])
small = [r for r in worse_h if r["operator"] != "rewrite"]
assert all(1 <= len(json.loads(r["edit"])) <= 2 for r in small) and len(small) == len(worse_h) - 1, \
    "A84: apart from one rewrite, the edit behind each replayed pair changed one or two fields of the active leaf"
# The pairs with the shared condition are nested: the child of one round is the incumbent of the next, and the first of
# them was applied to the twin of the deployed program. With one condition at every root, the children therefore
# run that twin wherever the condition is off.
chain = sorted(shared[0], key=lambda r: int(r["generation"]))
deployed_pair = next(r for r in worse_h if r["h"] == deployment["solver"])
assert chain[0]["incumbent"] == deployed_pair["matched_u"] and all(b["incumbent"] == a["h"] for a, b in zip(chain, chain[1:])) \
    and len({r["condition"] for r in chain}) == 1, \
    "A84: the children with the shared condition are nested, each on the previous one and the first on the twin of the " \
    "deployed program, and write the condition identically"
# Where the shared condition is off, these children run the twin of the deployed program, whose active leaf is the
# heavy-congestion leaf, while their own twins run an edited leaf with fewer trial starts and a smaller buffer.
abl_catalog = read_json(ABL / "freeze.json")["catalog"]
shared_leaves = [active(abl_catalog[r["matched_u"]]["evolved"])["projection"] for r in chain]
assert active(abl_catalog[chain[0]["incumbent"]]["evolved"]) == regimes["heavy"] \
    and len({x["starts"] for x in shared_leaves}) == 1 and shared_leaves[0]["starts"] < regimes["heavy"]["projection"]["starts"] \
    and max(x["buffer"] for x in shared_leaves) < regimes["heavy"]["projection"]["buffer"], \
    "A84: the twins of the pairs with the shared condition try fewer starts with a smaller buffer than the " \
    "heavy-congestion leaf, which their conditional children keep where the condition is off"
macro("TwinSharedStarts", shared_leaves[0]["starts"])
# The nested children are close to each other on the selection panel; the pairs differ through their twins.
child_means, twin_means = [float(r["selection_h"]) for r in chain], [float(r["selection_u"]) for r in chain]
child_spread, twin_spread = max(child_means) - min(child_means), max(twin_means) - min(twin_means)
assert child_spread < 0.5 < twin_spread and max(child_means) < min(twin_means), \
    "A84: the selection means of the children with the shared condition lie within half a minute of each other and " \
    "below those of their twins, which spread more widely"
macro("TwinSharedChildSpread", num(child_spread, 2))
macro("TwinSharedTwinSpread", num(twin_spread, 2))
macro("TwinSharedBufferMax", f"{max(x['buffer'] for x in shared_leaves):g}")
macro("TwinThreeUAbove", sum(float(three[n, "selection", "all", "u"]["ci95_low"]) > 0 for n in three_pairs))
three_h_cover = sum(float(three[n, "selection", "all", "h"]["ci95_low"]) <= 0 <= float(three[n, "selection", "all", "h"]["ci95_high"])
                    for n in three_pairs)
assert TWIN_PARTIAL or three_h_cover == len(three_pairs), \
    "A86: against the incumbent of its round, the interval of every child with the shared condition holds zero"
macro("TwinThreeHCover", three_h_cover)

# share of the decisions at which the new condition is on, and whether it switches within a case
conf_switching = sum(int(twin[pair_of[r["h"]], "confirmation", "all"]["cases_switching"]) for r in worse_h)
macro("TwinConfCases", len(worse_h) * (PHASES["a"] + PHASES["b"]))
macro("TwinConfSwitching", conf_switching)
sel_switching = sum(int(twin[pair_of[r["h"]], "selection", "all"]["cases_switching"]) for r in worse_h)
macro("TwinSelCases", thousands(sum(int(twin[pair_of[r["h"]], "selection", "all"]["cases"]) for r in worse_h)))
macro("TwinSelSwitching", thousands(sel_switching))
shift = [abs(twin_stat(r, "selection", "on_pct") - twin_stat(r, "confirmation", "on_pct")) for r in worse_h]
macro("TwinOnShiftMax", num(max(shift), 0))
macro("TwinOnShiftOverTen", sum(x > 10 for x in shift))

# The deployed program by regime: shares of its decisions on the confirmation cases of its round and on the panels.
# One decimal, so that the three shares of a panel add up to 100; fig-program prints the selection shares with the
# same rounding (figures/data_program.py compares its numbers with these macros).
dep_pair = pair_of[deployment["solver"]]
for panel, key in (("confirmation", "Conf"), ("selection", "Sel"), ("diagnostic", "Diag")):
    g = regime[panel, "all"]
    for name in ("heavy", "moderate", "light"):
        macro(f"Regime{name.capitalize()}{key}", num(float(g[f"{name}_pct"]), 1))
for scope, key in (("size=S", "S"), ("size=M", "M"), ("size=L", "L"), ("load=0.65", "Low"), ("load=0.95", "High")):
    if ("selection", scope) in regime:
        macro(f"RegimeHeavySel{key}", num(float(regime["selection", scope]["heavy_pct"]), 1))
        macro(f"RegimeLightSel{key}", num(float(regime["selection", scope]["light_pct"]), 1))
macro("RegimeDecisions", thousands(sum(int(regime[panel, "all"]["decisions"]) for panel in ("confirmation", "selection", "diagnostic"))))
macro("RegimeIdleDecisions", sum(int(regime[panel, "all"]["idle_decisions"]) for panel in ("confirmation", "selection", "diagnostic")))
assert all(int(g["unreachable_decisions"]) == 0 for g in regime.values()), \
    "A81: no decision of the replayed deployed program ends in a leaf that the implications between its conditions exclude"
assert float(regime["selection", "all"]["heavy_pct"]) > float(regime["confirmation", "all"]["heavy_pct"]), \
    "A81: the deployed program decides in heavy congestion more often on the selection cases than on the short confirmation cases of its round"

# ================================================================ search curves
cv = defaultdict(list)
for r in curves:
    cv[r["study"], r["method"], int(r["generation"])].append(r)
last = max(int(r["generation"]) for r in curves)
assert last == 30
def cmean(study: str, m: str, g: int, field: str) -> float:
    v = cv[study, m, g]
    assert len(v) == 3
    return avg(float(x[field]) for x in v)
cold_sel = {round(float(r["selection"]), 9) for r in curves if int(r["generation"]) == 0}
cold_diag = {round(float(r["diagnostic"]), 9) for r in curves if int(r["generation"]) == 0}
assert len(cold_sel) == 1 and len(cold_diag) == 1, "every run starts from the same cold program"
macro("SelCold", num(cold_sel.pop()))
macro("DiagCold", num(cold_diag.pop()))
for m in ARMS:
    macro(f"SelEnd{KEY[m]}", num(cmean("pce-ablation-v1", m, last, "selection"), 2))
    macro(f"DiagEnd{KEY[m]}", num(cmean("pce-ablation-v1", m, last, "diagnostic")))
for m in (LLM, "eoh", "evodr"):
    macro(f"SelEnd{KEY[m]}", num(cmean("formal-v4", m, last, "selection"), 2))
    macro(f"DiagEnd{KEY[m]}", num(cmean("formal-v4", m, last, "diagnostic")))
study_of = {m: ("pce-ablation-v1" if m in ARMS else "formal-v4") for m in (*ARMS, LLM, "eoh", "evodr")}
end_sel = {m: cmean(study_of[m], m, last, "selection") for m in study_of}
end_diag = {m: cmean(study_of[m], m, last, "diagnostic") for m in study_of}
assert sorted(end_sel, key=end_sel.get) == sorted(end_diag, key=end_diag.get), \
    "A39: after 30 rounds the diagnostic panel ranks the six LLM-based methods in the same order as the selection panel"
cold_diag_value = avg(float(r["diagnostic"]) for r in curves if int(r["generation"]) == 0)
assert end_diag["evodr"] >= cold_diag_value - 1e-9, \
    "A40: after 30 rounds the diagnostic mean of EvoDR is no lower than that of the cold program"
sel_end = {m: cmean("pce-ablation-v1", m, last, "selection") for m in ARMS}
diag_end = {m: cmean("pce-ablation-v1", m, last, "diagnostic") for m in ARMS}
assert max(ARMS, key=lambda m: diag_end[m]) == PCE, \
    "A27: on the 36 diagnostic cases, the final archive-best programs of PCE have the highest mean of the three variants"
assert all(sel_end[m] < cmean("formal-v4", b, last, "selection") for m in ARMS for b in LLM_BASELINES), \
    "A28: after 30 rounds every variant of PCE has a lower selection-panel mean than EoH and EvoDR"
sel_spread = max(sel_end.values()) - min(sel_end.values())
assert max(ARMS, key=lambda m: sel_end[m]) == PCE and sel_spread < 0.25, \
    "A35: on the selection panel, the final archive-best means of the three variants lie within 0.25 min, with PCE highest"
macro("SelSpread", num(sel_spread, 2))
macro("DiagSpread", num(max(diag_end.values()) - min(diag_end.values()), 1))
first_round_best = {}
for m in ARMS:
    target = sel_end[m]
    first_round_best[m] = min(g for g in range(last + 1) if cmean("pce-ablation-v1", m, g, "selection") <= target + 1e-9)
macro("SelRoundPCE", first_round_best[PCE])
macro("SelRoundPCEU", first_round_best[PCEU])

# search progress: the archive-best program after selected rounds (three-run means), in place of a curve figure
prog_cols = [("pce-ablation-v1", PCE), ("pce-ablation-v1", PCET), ("pce-ablation-v1", PCEU), ("formal-v4", PCET),
             ("formal-v4", LLM), ("formal-v4", "eoh"), ("formal-v4", "evodr")]
rows = []
for g in (0, 5, 10, 15, 20, 25, 30):
    vals = [cmean(st, m, g, "selection") for st, m in prog_cols]
    rows.append([str(g)] + [(rf"\textbf{{{num(v, 2)}}}" if g and v - min(vals) < 1e-9 else num(v, 2)) for v in vals])
vals = [cmean(st, m, last, "diagnostic") for st, m in prog_cols]
rows.append(["Diag."] + [(rf"\textbf{{{num(v, 2)}}}" if v - min(vals) < 1e-9 else num(v, 2)) for v in vals])
write_table("progress", "@{}l" + "r" * len(prog_cols) + "@{}",
            ["Round", "PCE", "PCE-T", "PCE-U", r"PCE-T$^\ast$", r"\shortstack{PCE-T\\+LLM$^\ast$}", r"EoH$^\ast$", r"EvoDR$^\ast$"],
            rows, groups={7: r"\midrule"})
cold_value = cmean("pce-ablation-v1", PCE, 0, "selection")
gain = {(st, m): cold_value - cmean(st, m, last, "selection") for st, m in prog_cols}
half = {m: min(g for g in range(last + 1) if cold_value - cmean("pce-ablation-v1", m, g, "selection") >= 0.5 * gain["pce-ablation-v1", m])
        for m in ARMS}
assert max(half.values()) <= 10, "A46: each of the three variants attained half of its final selection-panel gain within the first ten rounds"
assert min(gain["pce-ablation-v1", m] for m in ARMS) > 5 and gain["formal-v4", "eoh"] < 3 and gain["formal-v4", "evodr"] < 1, \
    "A47: each variant gained more than 5 min on the selection panel over the cold program, EoH less than 3 min and EvoDR less than 1 min"
first_sel, first_diag = cmean("formal-v4", PCET, last, "selection"), cmean("formal-v4", PCET, last, "diagnostic")
seven_sel = {c: cmean(c[0], c[1], last, "selection") for c in prog_cols}
seven_diag = {c: cmean(c[0], c[1], last, "diagnostic") for c in prog_cols}
assert all(first_sel < sel_end[m] and first_diag < diag_end[m] for m in ARMS) \
    and sorted(seven_sel, key=seven_sel.get) == sorted(seven_diag, key=seven_diag.get), \
    "A45: after 30 rounds the first-study runs of PCE-T have a lower selection-panel and diagnostic mean than each second-study variant, and the two panels rank the seven series alike"
macro("SelHalfRoundMax", max(half.values()))
macro("SelGainMin", num(min(gain["pce-ablation-v1", m] for m in ARMS), 2))
macro("SelGainMax", num(max(gain["pce-ablation-v1", m] for m in ARMS), 2))
macro("SelGainEoH", num(gain["formal-v4", "eoh"], 2))
macro("SelGainEvoDR", num(gain["formal-v4", "evodr"], 2))
macro("SelEndFirstPCET", num(first_sel, 2))

# ================================================================ agents, edits and round limits
cost = defaultdict(lambda: defaultdict(float))
for r in round_costs:
    for k in ("calls", "output_tokens", "candidate_episodes", "promotion_episodes", "wall_seconds_recorded", "known_input_tokens"):
        cost[r["method"]][k] += float(r[k])
SECOND, FIRST = "pce-ablation-v1", "formal-v4"
stat_rows = [(SECOND, PCE, "PCE"), (SECOND, PCET, "PCE-T"), (SECOND, PCEU, "PCE-U"), (FIRST, PCET, r"PCE-T$^\ast$"),
             (FIRST, LLM, r"PCE-T+LLM$^\ast$"), (FIRST, "eoh", r"EoH$^\ast$"), (FIRST, "evodr", r"EvoDR$^\ast$")]
archive_size = {(SECOND, m): int(arms[m]["archive"]) for m in ARMS}
archive_size.update({(FIRST, m): len(set().union(*(set(f4_freeze["eligible"][f"{m}/{sd_}"]) for sd_ in SEEDS)))
                     for m in (PCET, LLM, "eoh", "evodr")})
assert archive_size[FIRST, PCET] == len(first_archive)


def ac(st: str, m: str, role: str, field: str) -> int:
    return int(agent_calls[st, m, role][field])


def ss(st: str, m: str, field: str) -> int:
    return int(search_stats[st, m][field])


rows = []
for st, m, label in stat_rows:
    assert ac(st, m, "diagnosis", "calls") == ac(st, m, "design", "calls") == ss(st, m, "rounds") == 90
    total = sum(ac(st, m, role, "calls") for role in ROLES)
    assert total == (int(cost[m]["calls"]) if st == SECOND else int(f4_costs[m]["logical_deepseek_calls"])), \
        f"the calls of the three requests add up to the charged calls: {st} {m}"
    rows.append([label, str(ac(st, m, "diagnosis", "cut_at_cap")), str(ac(st, m, "design", "cut_at_cap")),
                 str(ac(st, m, "repair", "calls")), str(ac(st, m, "repair", "cut_at_cap")),
                 str(ss(st, m, "requested_edits")), str(ss(st, m, "compiled_edits")),
                 num(100 * ss(st, m, "compiled_edits") / ss(st, m, "requested_edits")),
                 str(ss(st, m, "rounds_without_edit")), str(ss(st, m, "simulated_children")), str(ss(st, m, "eligible")),
                 str(ss(st, m, "incumbent_changes")), str(archive_size[st, m])])
for m in ARMS:
    assert ss(SECOND, m, "incumbent_changes") == int(arms[m]["incumbent_changes"]) \
        and ss(SECOND, m, "eligible") == int(arms[m]["u_eligible"]) + int(arms[m].get("h_eligible") or 0), \
        f"the search statistics agree with the mechanism counts: {m}"
assert ss(FIRST, PCET, "incumbent_changes") == len(first_changes)
write_table("search", "@{}l" + "r" * 12 + "@{}",
            ["Method", "Cut", "Cut", "Calls", "Cut", "Requested", "Compiled", r"(\%)", r"\shortstack{Empty\\rounds}",
             r"\shortstack{Simulated\\programs}", r"\shortstack{Eligible\\programs}", r"\shortstack{Incumbent\\changes}",
             r"\shortstack{Archived\\programs}"], rows, groups={3: r"\midrule"},
            head=[r"& \multicolumn{1}{c}{Diagnosis} & \multicolumn{1}{c}{Design} & \multicolumn{2}{c}{Repair} & "
                  r"\multicolumn{3}{c}{Edits} & & & & & \\", r"\cmidrule(lr){2-2}\cmidrule(lr){3-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}"])
diag_cut = [ac(st, m, "diagnosis", "cut_at_cap") for st, m, _ in stat_rows]
assert all(0.25 * 90 <= x <= 0.5 * 90 for x in diag_cut), \
    "A48: for every LLM-based design method, between a quarter and a half of the diagnosis replies were cut at the output cap"
macro("DiagCutMin", min(diag_cut))
macro("DiagCutMax", max(diag_cut))
hyp = {m: ss(SECOND, m, "hypothesis_valid") for m in ARMS}
assert 0.45 <= hyp[PCE] / 90 <= 0.55 and all(hyp[PCE] <= hyp[m] <= 0.65 * 90 for m in ARMS) \
    and hyp[PCE] + ac(SECOND, PCE, "diagnosis", "cut_at_cap") + ss(SECOND, PCE, "hypothesis_too_long") == 90, \
    "A49: the diagnosis agent of PCE delivered a valid hypothesis in about half of the rounds, the fewest of the three variants"
for m in ARMS:
    macro(f"HypValid{KEY[m]}", hyp[m])
    macro(f"HypChanges{KEY[m]}", ss(SECOND, m, "changes_with_hypothesis"))
    macro(f"NoHyp{KEY[m]}", 90 - hyp[m])
    macro(f"NoHypChanges{KEY[m]}", ss(SECOND, m, "changes_without_hypothesis"))
    assert ss(SECOND, m, "changes_with_hypothesis") + ss(SECOND, m, "changes_without_hypothesis") == int(arms[m]["incumbent_changes"])
macro("HypCutPCE", ac(SECOND, PCE, "diagnosis", "cut_at_cap"))
macro("HypLongPCE", ss(SECOND, PCE, "hypothesis_too_long"))
with_h = (sum(ss(SECOND, m, "changes_with_hypothesis") for m in ARMS), sum(hyp.values()))
without_h = (sum(ss(SECOND, m, "changes_without_hypothesis") for m in ARMS), 270 - sum(hyp.values()))
rate = {m: (ss(SECOND, m, "changes_with_hypothesis") / hyp[m], ss(SECOND, m, "changes_without_hypothesis") / (90 - hyp[m])) for m in ARMS}
assert abs(with_h[0] / with_h[1] - without_h[0] / without_h[1]) < 0.05 and rate[PCE][0] < rate[PCE][1] \
    and rate[PCET][0] > rate[PCET][1] and rate[PCEU][0] < rate[PCEU][1], \
    "A50: pooled over the three variants, rounds with and without a valid hypothesis changed the incumbent at rates within five percentage points, and the direction of the difference differs between the variants"
macro("HypChangesAll", with_h[0])
macro("HypValidAll", with_h[1])
macro("NoHypChangesAll", without_h[0])
macro("NoHypAll", without_h[1])
macro("HypRateAll", num(100 * with_h[0] / with_h[1], 0))
macro("NoHypRateAll", num(100 * without_h[0] / without_h[1], 0))
second_calls = [r for (st, m, role), r in agent_calls.items() if st == SECOND]
cut_share = sum(int(r["reasoning_tokens_cut"]) for r in second_calls) / sum(int(r["output_tokens_cut"]) for r in second_calls)
full_share = sum(int(r["reasoning_tokens_complete"]) for r in second_calls) / sum(int(r["output_tokens_complete"]) for r in second_calls)
assert cut_share > 0.95 and full_share > 0.9, \
    "A66: in the replies of the second study that were cut at the cap, reasoning tokens account for more than 95% of the output tokens, and for more than 90% in the complete replies"
macro("CutReasoningShare", num(100 * cut_share))
macro("CompleteReasoningShare", num(100 * full_share, 0))
macro("CutRepliesSecond", sum(int(r["cut_at_cap"]) for r in second_calls))
macro("RepliesSecond", sum(int(r["calls"]) for r in second_calls))
design_cut = {(st, m): ac(st, m, "design", "cut_at_cap") for st, m, _ in stat_rows}
assert all(design_cut[SECOND, m] > 30 for m in ARMS) and design_cut[FIRST, "eoh"] < 9 and design_cut[FIRST, "evodr"] < 9, \
    "A51: the design reply was cut at the output cap in more than a third of the rounds of PCE, PCE-T and PCE-U and in fewer than a tenth of the rounds of EoH and EvoDR"
for m in ARMS:
    macro(f"DesignCut{KEY[m]}", design_cut[SECOND, m])
    macro(f"Compiled{KEY[m]}", ss(SECOND, m, "compiled_edits"))
    macro(f"CompiledPct{KEY[m]}", num(100 * ss(SECOND, m, "compiled_edits") / ss(SECOND, m, "requested_edits"), 0))
    macro(f"EmptyRounds{KEY[m]}", ss(SECOND, m, "rounds_without_edit"))
macro("RequestedPCE", ss(SECOND, PCE, "requested_edits"))
macro("RepairCutPCE", ac(SECOND, PCE, "repair", "cut_at_cap"))
for m in LLM_BASELINES:
    macro(f"DesignCut{KEY[m]}", design_cut[FIRST, m])
    macro(f"Compiled{KEY[m]}", ss(FIRST, m, "compiled_edits"))
    macro(f"CompiledPct{KEY[m]}", num(100 * ss(FIRST, m, "compiled_edits") / ss(FIRST, m, "requested_edits"), 1))
macro("RequestedBaseline", ss(FIRST, "eoh", "requested_edits"))
assert all(ss(FIRST, b, "requested_edits") == 5 * ss(FIRST, b, "rounds") for b in LLM_BASELINES) \
    and all(ss(SECOND, m, "requested_edits") == alloc["slots"] * ss(SECOND, m, "rounds") for m in ARMS) \
    and ss(FIRST, PCET, "requested_edits") == alloc["slots"] * ss(FIRST, PCET, "rounds") \
    and ss(FIRST, LLM, "requested_edits") < alloc["slots"] * ss(FIRST, LLM, "rounds"), \
    "every round has four slots under PCE, PCE-T and PCE-U and five under EoH and EvoDR, and fewer on average under PCE-T+LLM"
macro("NSlotsBaseline", ss(FIRST, "eoh", "requested_edits") // ss(FIRST, "eoh", "rounds"))
slot_options = sorted(v["slots"] for v in ALLOCATIONS.values())
assert slot_options == [2, 3, 4] and "allocation" in SPACE and "token_split" in SPACE \
    and all(ac(st, m, "diagnosis", "max_output_tokens") == split["diagnosis"] for st, m, _ in stat_rows if m != LLM) \
    and ac(FIRST, LLM, "diagnosis", "max_output_tokens") == max(v["diagnosis"] for v in TOKEN_SPLITS.values()) > split["diagnosis"], \
    "the outer LLM of PCE-T+LLM chooses two to four slots and the token limits of a round, and every other method keeps the limit of 2,200 tokens for the diagnosis agent"
for m in ARMS:
    macro(f"Simulated{KEY[m]}", ss(SECOND, m, "simulated_children"))
macro("EligiblePCE", ss(SECOND, PCE, "eligible"))
for m in LLM_BASELINES:
    macro(f"RepairCalls{KEY[m]}", ac(FIRST, m, "repair", "calls"))
assert ss(SECOND, PCEU, "simulated_children") < 0.5 * ss(SECOND, PCE, "simulated_children") \
    and cost[PCEU]["candidate_episodes"] < 0.6 * cost[PCE]["candidate_episodes"], \
    "A67: PCE-U simulated fewer than half as many programs as PCE and charged fewer than three fifths of its candidate episodes"
assert ac(SECOND, PCE, "repair", "calls") > max(ac(FIRST, b, "repair", "calls") for b in LLM_BASELINES), \
    "A68: PCE needed the repair call in more rounds than EoH and EvoDR"
share = {(st, m): ss(st, m, "compiled_edits") / ss(st, m, "requested_edits") for st, m, _ in stat_rows}
assert min(share[FIRST, b] for b in LLM_BASELINES) > 0.95 and 0.75 <= share[SECOND, PCE] <= 0.85 \
    and max(share[SECOND, PCET], share[SECOND, PCEU]) < share[SECOND, PCE] \
    and ss(FIRST, "eoh", "requested_edits") == ss(FIRST, "evodr", "requested_edits") == 450, \
    "A52: EoH and EvoDR compiled more than 95% of their requested edits, PCE about four fifths, and PCE-T and PCE-U fewer than PCE"
assert all(ss(FIRST, b, "rounds_without_edit") == 0 for b in LLM_BASELINES) and all(ss(SECOND, m, "rounds_without_edit") > 10 for m in ARMS), \
    "A53: every round of EoH and EvoDR compiled at least one edit, while more than ten rounds of each variant of PCE compiled none"

# use of the round limits by PCE
def use(q: str, field: str) -> float:
    return float(round_use[PCE, q][field])


token_rows = []
for role, label in (("diagnosis", "Output tokens, diagnosis agent"), ("design", "Output tokens, design agent"),
                    ("repair", "Output tokens, repair call")):
    r = agent_calls[SECOND, PCE, role]
    assert int(r["cap"]) == split[role] and int(r["max_output_tokens"]) == split[role], "the largest reply of each request reached its cap"
    token_rows.append([label, thousands(split[role]), thousands(round(float(r["mean_output_tokens"]))),
                       thousands(int(r["max_output_tokens"])), r["cut_at_cap"]])
assert int(use("calls", "max")) == LIMIT["calls"] and int(use("output_tokens", "max")) == LIMIT["output_tokens"] \
    and int(use("children", "max")) == 2 * alloc["slots"] and int(use("promotion_episodes", "max")) == LIMIT["promotion_episodes"] \
    and int(use("population", "max")) == evolution.POPULATION_LIMIT["paired-program"]
limit_rows = token_rows + [
    ["LLM calls", str(LIMIT["calls"]), num(use("calls", "mean"), 2), str(int(use("calls", "max"))), round_use[PCE, "calls"]["at_max"]],
    [r"Output tokens, whole round$^\dagger$", thousands(LIMIT["output_tokens"]), thousands(round(use("output_tokens", "mean"))),
     thousands(int(use("output_tokens", "max"))), round_use[PCE, "output_tokens"]["at_max"]],
    ["Compiled children", str(2 * alloc["slots"]), num(use("children", "mean"), 2), str(int(use("children", "max"))),
     round_use[PCE, "children"]["at_max"]],
    ["Candidate episodes", str(LIMIT["candidate_episodes"]), num(use("candidate_episodes", "mean"), 2),
     str(int(use("candidate_episodes", "max"))), round_use[PCE, "candidate_episodes"]["at_max"]],
    ["Promotion episodes", str(LIMIT["promotion_episodes"]), num(use("promotion_episodes", "mean"), 2),
     str(int(use("promotion_episodes", "max"))), round_use[PCE, "promotion_episodes"]["at_max"]],
    ["Population size", str(evolution.POPULATION_LIMIT["paired-program"]), num(use("population", "mean"), 2),
     str(int(use("population", "max"))), round_use[PCE, "population"]["at_max"]]]
write_table("limits", "@{}lrrrr@{}", ["Quantity per round", "Limit", "Mean", "Max", "At max"], limit_rows,
            groups={3: r"\addlinespace[1pt]", 5: r"\addlinespace[1pt]"})
full_pop = int(round_use[PCE, "population"]["at_max"])
assert full_pop > 0.8 * 90, "A55: the population of PCE held six programs in more than four fifths of the rounds"
macro("FullPopRoundsPCE", full_pop)
macro("MeanPopPCE", num(use("population", "mean"), 1))
macro("MeanCallsPCE", num(use("calls", "mean"), 2))
macro("MeanTokensPCE", thousands(round(use("output_tokens", "mean"))))
macro("MeanChildrenPCE", num(use("children", "mean"), 1))
macro("FullChildrenRoundsPCE", round_use[PCE, "children"]["at_max"])
macro("MeanCandPCE", num(use("candidate_episodes", "mean"), 0))
macro("MeanPromPCE", num(use("promotion_episodes", "mean"), 1))

# edits of PCE by slot operator
ops = ("local", "crossover", "rewrite", "transfer", "explore")
slot_fields = ("requested", "compiled", "forwarded", "eligible_u", "eligible_h", "incumbent_u", "incumbent_h")
sl = {o: {f: int(slot_rows[PCE, o][f]) for f in slot_fields} for o in ops}
rows = [[OPERATOR[o].capitalize()] + [str(sl[o][f]) for f in slot_fields] for o in ops]
totals = {f: sum(sl[o][f] for o in ops) for f in slot_fields}
rows.append(["Total"] + [str(totals[f]) for f in slot_fields])
assert totals["requested"] == ss(SECOND, PCE, "requested_edits") and totals["compiled"] == ss(SECOND, PCE, "compiled_edits") \
    and totals["forwarded"] == int(arms[PCE]["u_confirmed"]) and totals["eligible_u"] == int(arms[PCE]["u_eligible"]) \
    and totals["eligible_h"] == int(arms[PCE]["h_eligible"]) and totals["incumbent_h"] == int(arms[PCE]["incumbent_changes_h"]) \
    and totals["incumbent_u"] + totals["incumbent_h"] == int(arms[PCE]["incumbent_changes"]), \
    "the slot counts add up to the mechanism counts of PCE"
write_table("slots", "@{}lrrrrrrr@{}",
            ["Slot", "Requested", "Compiled", "Forwarded", r"$P^{\mathrm{u}}$", r"$P^{\mathrm{c}}$", r"$P^{\mathrm{u}}$", r"$P^{\mathrm{c}}$"],
            rows, groups={5: r"\midrule"},
            head=[r"& \multicolumn{3}{c}{Edits} & \multicolumn{2}{c}{Eligible} & \multicolumn{2}{c}{Incumbent} \\",
                  r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}"])
inc = {o: sl[o]["incumbent_u"] + sl[o]["incumbent_h"] for o in ops}
elig = {o: sl[o]["eligible_u"] + sl[o]["eligible_h"] for o in ops}
default_ops = ("local", "crossover", "rewrite", "transfer")
assert all(max(ops, key=lambda o: sl[o][f]) == "local" for f in ("forwarded",)) and max(ops, key=inc.get) == "local" \
    and max(ops, key=elig.get) == "local" and min(default_ops, key=inc.get) == "rewrite" and inc["rewrite"] == 1 \
    and sl["rewrite"]["compiled"] == sl["local"]["compiled"], \
    "A56: under PCE, local edits supplied the most forwarded edits, eligible children and incumbent changes of the slot operators, and rewrites compiled as often as local edits but led to one incumbent change"
macro("SlotLocalForwarded", sl["local"]["forwarded"])
macro("SlotLocalEligible", elig["local"])
macro("SlotLocalIncumbent", inc["local"])
macro("SlotCrossoverIncumbent", inc["crossover"])
macro("SlotTransferIncumbent", inc["transfer"])
macro("SlotRewriteForwarded", sl["rewrite"]["forwarded"])
macro("SlotRewriteIncumbent", inc["rewrite"])
macro("SlotRewriteCompiled", sl["rewrite"]["compiled"])
macro("SlotExploreRequested", sl["explore"]["requested"])
macro("SlotForwardedAll", totals["forwarded"])
macro("SlotCrossoverCompiled", sl["crossover"]["compiled"])
macro("SlotCrossoverRequested", sl["crossover"]["requested"])

# ================================================================ design cost
assert sum(cost[m]["calls"] for m in ARMS) == abl["logical_calls"] == 742
for m in ARMS:
    macro(f"Calls{KEY[m]}", int(cost[m]["calls"]))
    macro(f"OutTokens{KEY[m]}", num(cost[m]["output_tokens"] / 1e6, 2))
    macro(f"Cand{KEY[m]}", thousands(int(cost[m]["candidate_episodes"])))
    macro(f"Prom{KEY[m]}", int(cost[m]["promotion_episodes"]))
    macro(f"Hours{KEY[m]}", num(cost[m]["wall_seconds_recorded"] / 3600))
assert cost[PCE]["candidate_episodes"] > cost[PCET]["candidate_episodes"] > cost[PCEU]["candidate_episodes"], \
    "A29: PCE charged the most candidate episodes of the three variants and PCE-U the fewest"
pce_rounds = [r for r in round_costs if r["method"] == PCE]
assert len(pce_rounds) == len(SEEDS) * 30 and {int(float(r["calls"])) for r in pce_rounds} == {2, 3} \
    and max(int(float(r["candidate_episodes"])) for r in pce_rounds) == 60 < LIMIT["candidate_episodes"] \
    and max(int(float(r["promotion_episodes"])) for r in pce_rounds) <= LIMIT["promotion_episodes"], \
    "A44: every round of PCE called both agents, and no round made more than three calls or simulated more than 60 candidate episodes"
macro("RoundsPCE", len(pce_rounds))
macro("RepairRoundsPCE", sum(int(float(r["calls"])) == 3 for r in pce_rounds))
macro("MaxCandPCE", max(int(float(r["candidate_episodes"])) for r in pce_rounds))
macro("CallsPerRunPCE", "/".join(str(int(sum(float(r["calls"]) for r in pce_rounds if r["design_seed"] == str(sd)))) for sd in SEEDS))
for m in (LLM, "eoh", "evodr"):
    macro(f"Hours{KEY[m]}", num(float(f4_costs[m]["sum_run_wall_hours"])))
    macro(f"Cand{KEY[m]}", thousands(int(f4_costs[m]["candidate_episodes"])))
dev = next(r for r in round_costs if r["method"] == PCE and r["design_seed"] == "211" and r["generation"] == "15")
macro("DevSeed", SEED_NAMES[211])
macro("DevRound", 15)
macro("DevKnownTokens", thousands(int(dev["output_tokens"])))
macro("DevUpperTokens", thousands(int(dev["output_tokens"]) + split["repair"]))
assert int(dev["output_tokens"]) <= LIMIT["output_tokens"] < int(dev["output_tokens"]) + split["repair"]
macro("LogicalCalls", abl["logical_calls"])
macro("LogicalCallLimit", abl["design"]["registered_logical_call_limit"])
macro("PhysicalAttempts", abl["logical_calls"] + 1)
rows = []
for m in ARMS:
    c = cost[m]
    rows.append([NAME[m], str(int(c["calls"])), num(c["output_tokens"] / 1e3, 0), thousands(int(c["candidate_episodes"])),
                 str(int(c["promotion_episodes"])), num(c["wall_seconds_recorded"] / 3600, 2)])
for m in (PCET, LLM, "eoh", "evodr"):
    c = f4_costs[m]
    gpt = int(c["recorded_gpt_output_tokens"])
    rows.append([NAME[m] + r"$^\ast$", c["logical_deepseek_calls"],
                 num(int(c["deepseek_output_tokens"]) / 1e3, 0) + (rf" + {num(gpt / 1e3, 0)}" if gpt else ""),
                 thousands(int(c["candidate_episodes"])), c["promotion_episodes"], num(float(c["sum_run_wall_hours"]), 2)])
write_table("cost", "@{}lrrrrr@{}",
            ["Method", "Calls", r"\shortstack{Output\\tokens (k)}", r"\shortstack{Candidate\\episodes}",
             r"\shortstack{Promotion\\episodes}", "Hours"], rows, groups={3: r"\midrule"})
assert all(ss(SECOND, PCE, "compiled_edits") < ss(FIRST, b, "compiled_edits")
           and cost[PCE]["candidate_episodes"] < int(f4_costs[b]["candidate_episodes"])
           and cost[PCE]["calls"] > int(f4_costs[b]["logical_deepseek_calls"])
           and cost[PCE]["output_tokens"] > int(f4_costs[b]["deepseek_output_tokens"]) for b in LLM_BASELINES), \
    "A54: PCE compiled fewer edits and charged fewer candidate episodes than EoH and than EvoDR, with more LLM calls and output tokens"
for m in LLM_BASELINES:
    macro(f"Calls{KEY[m]}", f4_costs[m]["logical_deepseek_calls"])
    macro(f"OutTokens{KEY[m]}", num(int(f4_costs[m]["deepseek_output_tokens"]) / 1e6, 2))
macro("OuterTokensLLM", num(int(f4_costs[LLM]["recorded_gpt_output_tokens"]) / 1e6, 2))
macro("HoursFirstPCET", num(float(f4_costs[PCET]["sum_run_wall_hours"])))
assert float(f4_costs[PCET]["sum_run_wall_hours"]) > 1.5 * cost[PCET]["wall_seconds_recorded"] / 3600, \
    "A69: the first-study runs of PCE-T took more than 1.5 times the wall-clock time of their repetition in the second study"

# ================================================================ decision times
pce_max = float(dtimes["blind", PCE, "all"]["max_case_p95_ms"])
assert pce_max < 1000, "A30: the largest per-case P95 decision time of PCE on the test panel is below one second"
macro("PMaxPCE", f"{pce_max:.0f}")
macro("PMeanPCE", f"{float(dtimes['blind', PCE, 'all']['mean_case_p95_ms']):.0f}")
for size in ("S", "M", "L"):
    macro(f"DecisionCase{size}", num(float(dtimes["blind", PCE, size]["mean_decision_s_per_case"]), 1))
    macro(f"PMeanPCE{size}", f"{float(dtimes['blind', PCE, size]['mean_case_p95_ms']):.0f}")
macro("PRuleMax", f"{max(float(dtimes['blind', m, 'all']['mean_case_p95_ms']) for m in RULES):.0f}")
planners = (*ARMS, LLM, "eoh")                      # the five programs written in the planner language
others = tuple(m for m in ALL if m not in planners)
p95_l = {m: float(dtimes["blind", m, "L"]["mean_case_p95_ms"]) for m in ALL}
over_second = [m for m in ALL if float(dtimes["blind", m, "all"]["max_case_p95_ms"]) >= 1000]
assert min(p95_l[m] for m in planners) > max(p95_l[m] for m in others) and over_second == [LLM], \
    "A58: at size L, each of the five programs in the planner language has a larger mean P95 decision time than each of the six other programs, and only PCE-T+LLM exceeds one second on a case"
macro("PMaxLLM", thousands(round(float(dtimes["blind", LLM, "all"]["max_case_p95_ms"]))))
macro("PMeanEoHL", f"{p95_l['eoh']:.0f}")
macro("PMeanLLML", f"{p95_l[LLM]:.0f}")
macro("PMeanOthersMaxL", f"{max(p95_l[m] for m in others):.0f}")
macro("PMeanPlannersMinL", f"{min(p95_l[m] for m in planners):.0f}")
rows = []
for m in order:
    cells = [NAME[m] + ("" if m in ARMS else r"$^\ast$")]
    for size in ("S", "M", "L"):
        r = dtimes["blind", m, size]
        cells += [f"{float(r['mean_case_p95_ms']):.0f}", num(float(r["mean_decision_s_per_case"]), 1)]
    cells.append(f"{float(dtimes['blind', m, 'all']['max_case_p95_ms']):.0f}")
    rows.append(cells)
write_table("time", "@{}lrrrrrrr@{}",
            ["Method", "P95$_{\\mathrm{S}}$", "Total$_{\\mathrm{S}}$", "P95$_{\\mathrm{M}}$", "Total$_{\\mathrm{M}}$",
             "P95$_{\\mathrm{L}}$", "Total$_{\\mathrm{L}}$", "Max P95"], rows)

# ================================================================ supplement: per size, factors, per run
rows = []
for m in order:
    if m == PCE:
        continue
    cells = [NAME[m]]
    for size in ("S", "M", "L"):
        r = vs_size["blind", size, m]
        cells += [signed(float(r["primary_minus_method"])), ci(float(r["ci95_low"]), float(r["ci95_high"])), pval(float(r["holm_p"]))]
    rows.append(cells)
write_table("supp-bysize", "@{}lrrrrrrrrr@{}",
            ["Method", r"$\Delta_{\mathrm{S}}$", "95\\% CI", r"$p$", r"$\Delta_{\mathrm{M}}$", "95\\% CI", r"$p$",
             r"$\Delta_{\mathrm{L}}$", "95\\% CI", r"$p$"], rows)
macro("SizeMeanS", num(float(dsize["blind", "S", PCE]["mean_tardiness"])))
macro("SizeMeanM", num(float(dsize["blind", "M", PCE]["mean_tardiness"])))
macro("SizeMeanL", num(float(dsize["blind", "L", PCE]["mean_tardiness"])))

fm = {(r["method"], r["factor"], r["level"]): float(r["mean_tardiness"]) for r in factor_rows}
levels = [("scenario", "D1", "D1"), ("scenario", "D3", "D3"), ("scenario", "D4", "D4"),
          ("load", "0.65", r"$\rho=0.65$"), ("load", "0.95", r"$\rho=0.95$"),
          ("relocation", "0.5", r"$\eta=0.5$"), ("relocation", "2.0", r"$\eta=2.0$"),
          ("size", "S", "S"), ("size", "M", "M"), ("size", "L", "L")]
assert all(fm[PCE, f, lv] < fm[b, f, lv] for f, lv, _ in levels for b in BASELINES), \
    "A31: at every level of scenario, load ratio, relocation multiplier and size, PCE beats each of the seven baselines"
cols = list(order)
gaps = [100 * (min(fm[b, f, lv] for b in BASELINES) - fm[PCE, f, lv]) / min(fm[b, f, lv] for b in BASELINES) for f, lv, _ in levels]
rows = []
for (f, lv, label), gap in zip(levels, gaps):
    best_m = min(cols, key=lambda m: fm[m, f, lv])
    rows.append([label] + [(rf"\textbf{{{num(fm[m, f, lv])}}}" if m == best_m else num(fm[m, f, lv])) for m in cols] + [num(gap)])
short = {PCE: "PCE", PCET: "PCE-T", PCEU: "PCE-U", LLM: r"\shortstack{PCE-T\\+LLM}", "eoh": "EoH", "evodr": "EvoDR",
         "Graph-Residual": r"\shortstack{Graph-\\Residual}", "Urgent-ATC": r"\shortstack{Urgent-\\ATC}",
         "Periodic-ATC": r"\shortstack{Periodic-\\ATC}", "RH-ALNS": r"\shortstack{RH-\\ALNS}", "RH-MILP": r"\shortstack{RH-\\MILP}"}
write_table("factors", "@{}l" + "r" * len(cols) + "r@{}", ["Level"] + [short[m] for m in cols] + [r"\shortstack{Gap\\(\%)}"], rows,
            groups={3: r"\addlinespace[1pt]", 5: r"\addlinespace[1pt]", 7: r"\addlinespace[1pt]"})
macro("FactorGapMin", num(min(gaps)))
macro("FactorGapMax", num(max(gaps)))
gap_of = {(f, lv): g_ for (f, lv, _), g_ in zip(levels, gaps)}
best_of = {(f, lv): min(BASELINES, key=lambda b: fm[b, f, lv]) for f, lv, _ in levels}
first_of = {(f, lv): min(ALL, key=lambda m: fm[m, f, lv]) for f, lv, _ in levels}
pce_first = [(f, lv) for f, lv, _ in levels if first_of[f, lv] == PCE]
assert {k for k, b in best_of.items() if b != "eoh"} == {("scenario", "D1"), ("relocation", "0.5")} \
    and best_of["scenario", "D1"] == best_of["relocation", "0.5"] == "Urgent-ATC", \
    "A59: the best baseline is EoH at eight of the ten factor levels and Urgent-ATC at scenario D1 and at the fast relocation"
assert {k for k in first_of if first_of[k] != PCE} == {("size", "S")}, \
    "A60: PCE has the lowest mean of all eleven programs at every factor level except size S"
abs_gap = {size: min(fm[b, "size", size] for b in BASELINES) - fm[PCE, "size", size] for size in "SML"}
assert gap_of["size", "S"] == max(gaps) and gap_of["size", "S"] > gap_of["size", "M"] > gap_of["size", "L"] \
    and abs_gap["S"] < abs_gap["M"] < abs_gap["L"], \
    "A61: the relative gap of PCE to the best baseline is largest at size S and falls with the size, while the absolute gap grows with the size"
macro("NFactorFirstPCE", {9: "nine"}[len(pce_first)])
assert all(fm[m, "load", "0.95"] > fm[m, "load", "0.65"] and fm[m, "relocation", "2.0"] > fm[m, "relocation", "0.5"]
           and fm[m, "scenario", "D4"] > fm[m, "scenario", "D3"] > fm[m, "scenario", "D1"] for m in ALL), \
    "A65: for every method, the mean tardiness is higher at the high load ratio, at the slow relocation and in scenario D4 than in D3 than in D1"
for size in "SML":
    macro(f"AbsGap{size}", num(abs_gap[size]))
macro("FactorGapMinName", next(label for (f, lv, label), g_ in zip(levels, gaps) if g_ == min(gaps)))
for (f, lv), key in ((("load", "0.65"), "LoadLow"), (("load", "0.95"), "LoadHigh"), (("relocation", "0.5"), "RelocFast"),
                     (("relocation", "2.0"), "RelocSlow"), (("size", "S"), "SizeS"), (("size", "M"), "SizeM"), (("size", "L"), "SizeL"),
                     (("scenario", "D1"), "ScenOne"), (("scenario", "D3"), "ScenThree"), (("scenario", "D4"), "ScenFour")):
    macro(f"Gap{key}", num(gap_of[f, lv]))
macro("FactorLoadRatio", num(fm[PCE, "load", "0.95"] / fm[PCE, "load", "0.65"], 1))
macro("FactorRelocRatio", num(100 * (fm[PCE, "relocation", "2.0"] - fm[PCE, "relocation", "0.5"]) / fm[PCE, "relocation", "0.5"], 0))
macro("FactorUrgentRelocRatio", num(100 * (fm["Urgent-ATC", "relocation", "2.0"] - fm["Urgent-ATC", "relocation", "0.5"]) / fm["Urgent-ATC", "relocation", "0.5"], 0))

# ================================================================ schedule behavior (post hoc re-simulation)
# paper_assets/scripts/schedule_stats.py ran the deployed programs once more on the test panel and recorded what their
# schedules do. A method is reported only if every one of its cases reproduces the published mean tardiness. The
# fixed-layout rule is a reference without published values, not a compared method. SCHEDULE_PARTIAL=1 skips the
# completeness checks while the re-simulation is still running; no table or macro of such a run may be committed.
PARTIAL = os.environ.get("SCHEDULE_PARTIAL") == "1"
SCHED = {"PCE": PCE, "EoH": "eoh", "EvoDR": "evodr", "Urgent-ATC": "Urgent-ATC", "Periodic-ATC": "Periodic-ATC", "RH-ALNS": "RH-ALNS"}
REFERENCE = "Fixed-ATC"
SUFFIX = {"PCE": "PCE", "EoH": "EoH", "EvoDR": "EvoDR", "Urgent-ATC": "Urgent", "Periodic-ATC": "Periodic", "RH-ALNS": "ALNS",
          REFERENCE: "Fixed"}
sched_case = defaultdict(list)
for r in read_csv(DERIVED / "schedule-stats.csv"):
    sched_case[r["method"], r["case"]].append(r)
if PARTIAL:                                                      # keep only the cases whose online runs are all on file
    sched_case = defaultdict(list, {k: g for k, g in sched_case.items() if len(g) == (len(ONLINE_SEEDS) if k[0] == "RH-ALNS" else 1)})
n_test = sum(n for _, n in PANELS["blind"].values())
for name in SUFFIX:
    groups = [g for (m, _), g in sched_case.items() if m == name]
    runs = len(ONLINE_SEEDS) if name == "RH-ALNS" else 1
    if not PARTIAL:
        assert len(groups) == n_test and all(len(g) == runs for g in groups), \
            f"{name} is re-simulated on all {n_test} test cases with {runs} online run(s) per case"
    if name == REFERENCE:
        assert all(r["published"] == "" for g in groups for r in g), "the fixed-layout reference has no published values"
        continue
    assert all(r["reproduced"] == "1" and abs(avg(float(x["mean_tardiness"]) for x in g) - float(r["published"])) <= EPS
               for g in groups for r in g), \
        f"A70: the re-simulation reproduces the published mean tardiness of every test case of {name}"
    if not PARTIAL:
        assert abs(avg(avg(float(r["mean_tardiness"]) for r in g) for g in groups) - mean[SCHED[name]]) < 1e-6, \
            f"A70: the re-simulated test mean of {name} equals the released one"

SCHED_STAT = {
    "tardiness": lambda r: float(r["mean_tardiness"]),
    "moves": lambda r: int(r["moves"]) / int(r["orders"]),
    "transit": lambda r: 100 * float(r["transit_minutes"]) / (int(r["resources"]) * float(r["makespan"])),
    "busy": lambda r: 100 * float(r["busy_minutes"]) / (int(r["resources"]) * float(r["makespan"])),
    "H": lambda r: 100 * int(r["ops_H"]) / int(r["operations"]),
    "R": lambda r: 100 * int(r["ops_R"]) / int(r["operations"]),
    "HR": lambda r: 100 * int(r["ops_HR"]) / int(r["operations"]),
    "tardy": lambda r: 100 * int(r["tardy_orders"]) / int(r["orders"]),
}


def sched(name: str, stat: str, **where: str) -> float:
    """Mean over the test cases (equal weights) of a per-case statistic, itself a mean over the online runs of the case."""
    groups = [g for (m, _), g in sched_case.items() if m == name and all(g[0][k] == v for k, v in where.items())]
    return avg(avg(SCHED_STAT[stat](r) for r in g) for g in groups)


def cross_share(name: str) -> float:
    rows_ = [r for (m, _), g in sched_case.items() if m == name for r in g]
    return 100 * sum(int(r["moves_cross_stage"]) for r in rows_) / sum(int(r["moves"]) for r in rows_)


for name in SUFFIX:
    assert all(int(r["unconfigured"]) == 0 and int(r["ops_H"]) + int(r["ops_R"]) + int(r["ops_HR"]) == int(r["operations"])
               for (m, _), g in sched_case.items() if m == name for r in g), "every operation has a mode and no resource is unconfigured"
if not PARTIAL:
    for name, code in SCHED.items():                             # the re-simulated factor means are those of Table VI
        for factor, level in (("relocation", "0.5"), ("relocation", "2.0"), ("load", "0.65"), ("load", "0.95")):
            assert abs(sched(name, "tardiness", **{factor: level}) - fm[code, factor, level]) < 1e-6, (name, factor, level)
rows = []
for name in SUFFIX:
    rows.append([name + (r"$^\dagger$" if name == REFERENCE else ""),
                 num(sched(name, "moves", relocation="0.5"), 2), num(sched(name, "moves", relocation="2.0"), 2),
                 num(sched(name, "transit"), 1), num(sched(name, "H"), 1), num(sched(name, "R"), 1), num(sched(name, "HR"), 1),
                 num(sched(name, "tardy"), 1), num(sched(name, "tardiness"), 1)])
write_table("schedule", "@{}l" + "r" * 8 + "@{}",
            ["Method", r"$\eta=0.5$", r"$\eta=2.0$", r"\shortstack{Transit\\(\%)}", "H", "R", "HR", r"\shortstack{Tardy\\(\%)}",
             r"\shortstack{$\bar{T}$\\(min)}"], rows, groups={len(SCHED): r"\midrule"},
            head=[r" & \multicolumn{2}{c}{Moves per order} & & \multicolumn{3}{c}{Operations (\%)} & & \\",
                  r"\cmidrule(lr){2-3} \cmidrule(lr){5-7}"])
macro("SchMethods", {6: "six"}[len(SCHED)])
macro("SchEpisodes", thousands(sum(len(g) for g in sched_case.values())))
for name, suffix in SUFFIX.items():
    macro(f"SchMoves{suffix}", num(sched(name, "moves"), 2))
    macro(f"SchMovesFast{suffix}", num(sched(name, "moves", relocation="0.5"), 2))
    macro(f"SchMovesSlow{suffix}", num(sched(name, "moves", relocation="2.0"), 2))
    macro(f"SchTransit{suffix}", num(sched(name, "transit"), 1))
    macro(f"SchHR{suffix}", num(sched(name, "HR"), 1))
    macro(f"SchTardy{suffix}", num(sched(name, "tardy"), 1))
    macro(f"SchBusy{suffix}", num(sched(name, "busy"), 1))
    if name != REFERENCE:
        macro(f"SchCross{suffix}", num(cross_share(name), 0))
fixed = {key: sched(REFERENCE, "tardiness", **where) for key, where in
         (("all", {}), ("fast", {"relocation": "0.5"}), ("slow", {"relocation": "2.0"}), ("low", {"load": "0.65"}), ("high", {"load": "0.95"}))}
macro("FixedMean", num(fixed["all"]))
fixed_gain = {n: 100 * (fixed["all"] - sched(n, "tardiness")) / fixed["all"] for n in ("Urgent-ATC", "PCE")}
macro("FixedVsUrgent", num(fixed_gain["Urgent-ATC"], 0))
macro("FixedVsPCE", num(fixed_gain["PCE"], 0))
macro("FixedVsUrgentFast", num(100 * (fixed["fast"] - sched("Urgent-ATC", "tardiness", relocation="0.5")) / fixed["fast"], 0))
macro("FixedVsUrgentSlow", num(100 * (fixed["slow"] - sched("Urgent-ATC", "tardiness", relocation="2.0")) / fixed["slow"], 0))
macro("FixedVsPCEFast", num(100 * (fixed["fast"] - sched("PCE", "tardiness", relocation="0.5")) / fixed["fast"], 0))
macro("FixedVsPCESlow", num(100 * (fixed["slow"] - sched("PCE", "tardiness", relocation="2.0")) / fixed["slow"], 0))
macro("SchMovesDropPCE", num(100 * (1 - sched("PCE", "moves", relocation="2.0") / sched("PCE", "moves", relocation="0.5")), 0))
macro("SchMovesDropUrgent", num(100 * (1 - sched("Urgent-ATC", "moves", relocation="2.0") / sched("Urgent-ATC", "moves", relocation="0.5")), 0))
macro("SchHRGainPCE", num(sched("PCE", "HR") - sched(REFERENCE, "HR"), 1))
macro("SchMovesLowPCE", num(sched("PCE", "moves", load="0.65"), 2))
macro("SchMovesHighPCE", num(sched("PCE", "moves", load="0.95"), 2))
macro("SchHRLowPCE", num(sched("PCE", "HR", load="0.65"), 1))
macro("SchHRHighPCE", num(sched("PCE", "HR", load="0.95"), 1))

# qualitative claims of Section V-C and V-H on the re-simulated schedules
sched_order = sorted(SCHED, key=lambda n: sched(n, "tardiness"))  # the six re-simulated methods by test mean
low4, high2 = sched_order[:4], sched_order[4:]
assert sched_order[:2] == ["PCE", "EoH"] and set(high2) == {"Periodic-ATC", "RH-ALNS"}, \
    "A71: PCE and EoH have the lowest test means of the re-simulated methods, Periodic-ATC and RH-ALNS the highest"
assert max(sched(n, "moves") for n in low4) < min(sched(n, "moves") for n in high2), \
    "A71: the four re-simulated programs with the lowest tardiness make fewer moves per order than Periodic-ATC and RH-ALNS"
assert sched("RH-ALNS", "transit") > sched("PCE", "transit"), "A71: the resources of RH-ALNS spend more time in transit than those of PCE"
assert all(sched(n, "moves", relocation="2.0") < sched(n, "moves", relocation="0.5") for n in low4) \
    and all(sched(n, "moves", relocation="2.0") > sched(n, "moves", relocation="0.5") for n in high2), \
    "A72: the four programs with the lowest tardiness move less at the slow relocation, Periodic-ATC and RH-ALNS move more"
assert abs(sched("PCE", "moves", load="0.95") - sched("PCE", "moves", load="0.65")) \
    < abs(sched("PCE", "moves", relocation="2.0") - sched("PCE", "moves", relocation="0.5")), \
    "A72: the load ratio changes the moves per order of PCE less than the relocation multiplier does"
hr_order = sorted(SUFFIX, key=lambda n: -sched(n, "HR"))
assert set(hr_order[:2]) == {"PCE", "EoH"} and hr_order[-1] == REFERENCE, \
    "A73: PCE and EoH run the highest shares of operations in mode HR and the fixed-layout reference the lowest"
assert min(sched(n, "HR") for n in high2) > max(sched(n, "HR") for n in ("EvoDR", "Urgent-ATC")) \
    and min(sched(n, "tardiness") for n in high2) > max(sched(n, "tardiness") for n in ("EvoDR", "Urgent-ATC")), \
    "A73: Periodic-ATC and RH-ALNS reach higher shares of mode HR than EvoDR and Urgent-ATC at a higher tardiness"
assert all(int(r["moves"]) == 0 for (m, _), g in sched_case.items() if m == REFERENCE for r in g), "A74: the fixed-layout reference never relocates"
assert fixed["all"] > max(sched(n, "tardiness") for n in SCHED), "A74: the fixed-layout reference has the highest mean tardiness"
assert 100 / 3 < fixed_gain["Urgent-ATC"] < fixed_gain["PCE"], \
    "A74: greedy relocation lowers the mean tardiness of the fixed layout by more than a third, and PCE lowers it further"
assert min(SUFFIX, key=lambda n: sched(n, "tardy")) == "PCE" and sched("PCE", "tardy") > 80, \
    "A75: PCE has the lowest share of tardy orders, and this share exceeds 80%"
assert sched(REFERENCE, "busy") < min(sched(n, "busy") for n in SCHED), \
    "A74: the resources of the fixed-layout reference are busy for a smaller share of their time than under every relocating program"
within = {n: 100 - cross_share(n) for n in SCHED}                # share of the moves that stay within a stage, in percent
assert min(within["PCE"], within["EoH"]) > 2 * max(v for n, v in within.items() if n not in ("PCE", "EoH")), \
    "A73: PCE and EoH make a larger share of their moves within a stage than the other re-simulated programs"
macro("SchBusyMin", num(min(sched(n, "busy") for n in SCHED), 1))
macro("SchBusyMax", num(max(sched(n, "busy") for n in SCHED), 1))
macro("SchWithinPCE", num(within["PCE"], 0))
macro("SchWithinEoH", num(within["EoH"], 0))
macro("SchWithinOtherMax", num(max(v for n, v in within.items() if n not in ("PCE", "EoH")), 0))
urgent_gain = {k: 1 - sched("Urgent-ATC", "tardiness", relocation=lv) / fixed[k] for k, lv in (("fast", "0.5"), ("slow", "2.0"))}
assert urgent_gain["fast"] > urgent_gain["slow"] > 0, \
    "A74: the gain of greedy relocation over the fixed layout is positive at both relocation multipliers and larger at the fast one"
macro("SchMovesMin", num(min(sched(n, "moves") for n in low4), 2))
macro("SchMovesMax", num(max(sched(n, "moves") for n in low4), 2))
macro("SchTardyLowPCE", num(sched("PCE", "tardy", load="0.65"), 1))
macro("SchTardyHighPCE", num(sched("PCE", "tardy", load="0.95"), 1))

sd = defaultdict(dict)
for r in seed_rows:
    sd[r["study"], r["panel"], r["method"]][int(r["design_seed"])] = float(r["mean_tardiness"])
rows = []
for study, methods in (("pce-ablation-v1", ARMS), ("formal-v4", (PCET, LLM, "adaptive", "random-workflow", "eoh", "evodr",
                                                                 "Graph-Residual"))):
    for m in methods:
        cells = [NAME[m] + ("" if study == "pce-ablation-v1" else r"$^\ast$")]
        for panel in ("blind", "transfer"):
            vals = sd[study, panel, m]
            low = min(vals.values())
            cells += [(rf"\underline{{{num(vals[s], 2)}}}" if vals[s] == low else num(vals[s], 2)) for s in SEEDS]
            cells += [num(avg(vals.values()), 2), num(stdev(vals.values()), 2)]
        rows.append(cells)
write_table("runs", "@{}lrrrrrrrrrr@{}", ["Method", "A", "B", "C", "Mean", "SD", "A", "B", "C", "Mean", "SD"], rows,
            groups={3: r"\midrule"}, head=[r"& \multicolumn{5}{c}{Test panel} & \multicolumn{5}{c}{Transfer panel} \\",
                                            r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}"])
run_sd = {(study, m): stdev(sd[study, "blind", m].values()) for study, methods in
          (("pce-ablation-v1", ARMS), ("formal-v4", (PCET, LLM, "adaptive", "random-workflow", "eoh", "evodr", "Graph-Residual")))
          for m in methods}
for m in ARMS:
    assert abs(run_sd["pce-ablation-v1", m] - ssd["blind", m]) < 1e-6, "the per-run standard deviation reproduces the released summary"
family = [("pce-ablation-v1", m) for m in ARMS] + [("formal-v4", PCET), ("formal-v4", LLM)]
family_runs = [v for st, m in family for v in sd[st, "blind", m].values()]
rival_runs = [v for m in ("eoh", "evodr", "Graph-Residual") for v in sd["formal-v4", "blind", m].values()]
assert len(family_runs) == 15 and len(rival_runs) == 9 and max(family_runs) < min(rival_runs), \
    "A62: each of the 15 runs of PCE, PCE-T, PCE-U and of the first-study PCE-T and PCE-T+LLM has a lower test mean than every run of EoH, EvoDR and Graph-Residual"
t_family = [v for st, m in family for v in sd[st, "transfer", m].values()]
t_eoh = sd["formal-v4", "transfer", "eoh"].values()
assert max(t_family) > min(t_eoh), "A64: on the transfer panel, the runs of the PCE variants and of EoH overlap"
macro("FamilyRunMax", num(max(family_runs), 2))
macro("FamilyRunMin", num(min(family_runs), 2))
macro("RivalRunMin", num(min(rival_runs), 2))
# the sentence of Section V-B speaks of the fifteen runs of this family, so the range of the standard deviation is taken over it
family_sd = {k: run_sd[k] for k in family}
assert min(family_sd, key=family_sd.get) == ("formal-v4", LLM), "PCE-T+LLM has the smallest standard deviation between its runs"
sd_max = max(family_sd, key=family_sd.get)
macro("RunSDLLM", num(run_sd["formal-v4", LLM], 2))
macro("RunSDMax", num(family_sd[sd_max], 2))
macro("RunSDMaxName", ("the first-study " if sd_max == ("formal-v4", PCET) else "") + NAME[sd_max[1]])
macro("TFamilyRunMin", num(min(t_family), 2))
macro("TFamilyRunMax", num(max(t_family), 2))
macro("TEoHRunMin", num(min(t_eoh), 2))
# two runs of different studies froze programs that act alike: an always-on switch around a common leaf
abl_freeze = read_json(ABL / "freeze.json")
twin_a = abl_freeze["catalog"][abl_freeze["runs"][f"{PCE}/211"]]["evolved"]
twin_b = f4_freeze["catalog"][f4_freeze["runs"][f"{PCET}/101"]]["evolved"]
assert twin_a["switch"] == "route_spread - 0.15" and twin_a["then"] == twin_b and "switch" not in twin_b \
    and all(abs(sd["pce-ablation-v1", pn, PCE][211] - sd["formal-v4", pn, PCET][101]) < 1e-9 for pn in ("blind", "transfer")), \
    "A63: the program frozen from run B of PCE wraps the leaf frozen from run A of the first-study PCE-T in a switch that is on in every state, and both have the same test and transfer means"
macro("SameProgramMean", num(sd["pce-ablation-v1", "blind", PCE][211], 2))
assert max(sd["pce-ablation-v1", "blind", PCE].values()) < min(v for m in LLM_BASELINES for v in sd["formal-v4", "blind", m].values()), \
    "A32: every run of PCE has a lower test mean than every run of EoH and EvoDR"
macro("SeedMaxPCE", num(max(sd["pce-ablation-v1", "blind", PCE].values()), 2))
macro("SeedMinLLMBaseline", num(min(v for m in LLM_BASELINES for v in sd["formal-v4", "blind", m].values()), 2))

# ================================================================ supplement: first study
act = defaultdict(lambda: [0, 0, 0])
for r in f4_activation:
    a = act[r["method"]]
    a[0] += int(r["requested"]); a[1] += int(r["predicate_true"]); a[2] += int(r["applied"])
assert act["adaptive"][0] == act["adaptive"][1] == act["adaptive"][2], \
    "A33: every predicate of the gated controller evaluated true, so it applied every requested edit"
macro("OuterEditsLLM", act["always"][2])
macro("OuterEditsGated", act["adaptive"][2])
first_methods = sorted(old_main, key=lambda m: float(old_main[m]["mean_tardiness_minutes"]))
rows = []
for m in first_methods:
    reg = old_registered.get(m)
    reg_cells = ["--", "--"] if m == LLM else [signed(float(reg["primary_minus_method"])), pval(float(reg["holm_p"]))]
    c = f4_costs.get(m)
    cost_cells = [num(float(c["sum_run_wall_hours"]), 1), thousands(int(c["candidate_episodes"]))] if c else ["--", "--"]
    rows.append([NAME[m], num(float(old_main[m]["mean_tardiness_minutes"])), *reg_cells, *cost_cells])
write_table("supp-first", "@{}lrrrrr@{}",
            ["Method", r"$\bar{T}$", r"$\Delta_{\mathrm{reg}}$", r"$p_{\mathrm{Holm}}$", "Hours", r"\shortstack{Cand.\\episodes}"], rows)
assert all(float(old_registered[b]["holm_p"]) < 0.05 and float(old_registered[b]["primary_minus_method"]) < 0 for b in BASELINES), \
    "A34: in the registered analysis of the first study, PCE-T+LLM beats each of the seven baselines with Holm p < 0.05 over ten"
macro("RegHolmMax", pval(max(float(old_registered[b]["holm_p"]) for b in BASELINES)))

# rule tuning and workflow space
rows = []
labels = {"period_minutes": "period (min)", "atc_k": r"$\xi$", "milp_seconds": "limit (s)", "milp_moves": "moves",
          "alns_iterations": "iterations", "alns_moves": "moves"}
for m in RULES:
    t = f4_tuning[m]
    short_list = [json.dumps(s["parameters"], sort_keys=True) for s in t["shortlist"]]
    for h, g in sorted(t["grid"].items(), key=lambda kv: json.dumps(kv[1]["parameters"], sort_keys=True)):
        p = g["parameters"]
        setting = ", ".join(f"{labels[k]} {v:g}" for k, v in p.items())
        mark = r"\checkmark" if json.dumps(p, sort_keys=True) in short_list else ""
        final = r"\checkmark" if p == par[m] else ""
        rows.append([NAME[m], setting, num(t["scores"][h], 2), mark, final])
write_table("supp-tuning", "@{}llrcc@{}", ["Method", "Setting", "Tuning $\\bar{T}$", "Shortlist", "Frozen"], rows)
rows = [[k.replace("_", " "), ", ".join(v), v[0]] for k, v in SPACE.items()]
write_table("supp-space", "@{}lp{48mm}l@{}", ["Field", "Values", "Default"], rows)
macro("GraphEpochs", "/".join(str(f4_graph[s]["best_epoch"]) for s in sorted(f4_graph)))

# deployed program, field by field (supplement)
from agent.paper.evolution_policy import SEED as COLD  # noqa: E402
from agent.paper.visible_projection import DEFAULT as PROJECTION_DEFAULT  # noqa: E402


def leaf_fields(leaf: dict) -> list[str]:
    proj = dict(PROJECTION_DEFAULT, **leaf.get("projection", {}))
    return [", ".join(g.replace("_", " ") for g in leaf["generators"]), str(leaf["width"]),
            "yes" if leaf["pairs"] else "no", f"{leaf['margin']:g}", rf"\texttt{{{leaf['gate']}}}",
            rf"\texttt{{{leaf['layout']}}}", rf"\texttt{{{leaf['dispatch']}}}", str(proj["arrivals"]),
            str(proj["starts"]), f"{proj['buffer']:g}"]


fields = ["generators", "neighbor width", "pairs", r"margin $\theta_\ell$", "gate", "layout expression",
          "dispatch expression", "anticipated arrivals", r"trial starts $\sigma_\ell$", r"buffer $\beta_\ell$"]
cols = [leaf_fields(COLD), leaf_fields(regimes["light"]), leaf_fields(regimes["moderate"]), leaf_fields(regimes["heavy"]),
        leaf_fields(regimes["dead"])]
write_table("supp-program", r"@{}l" + r">{\raggedright\arraybackslash}p{21mm}" * 5 + "@{}",
            ["Field", "Cold program", "Light", "Moderate", "Heavy", "Fallback F"],
            [[f] + [c[i] for c in cols] for i, f in enumerate(fields)])

# ================================================================ audits
macro("ReplayTest", thousands(old_replay["panels"]["blind"]["replayed_schedules"]))
macro("ReplayTransfer", thousands(old_replay["panels"]["transfer"]["replayed_schedules"]))
macro("VerifiedNewTest", thousands(abl["panels"]["blind"]["verified_new_schedules"]))
macro("VerifiedNewTransfer", thousands(abl["panels"]["transfer"]["verified_new_schedules"]))
macro("ReplayedRounds", abl["design_replay"]["replayed_rounds"])
macro("OnlineDecisions", thousands(f4_online["total_paired_decisions"]))
macro("OnlineSolvers", len(f4_online["scope"]["solvers"]))

# ================================================================ write the macros
lines = ["% generated by paper_assets/scripts/make_tables.py -- do not edit by hand"]
lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
(MACROS / "results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"[macros] {MACROS / 'results.tex'}: {len(macros)} macros")
print("[ALL OK] tables and macros regenerated; every qualitative claim holds")
