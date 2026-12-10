"""Tables and the written report of a stage, rendered from the analysis.

``write`` stores under ``<stage root>/analysis/``:

  analysis.json        everything, machine readable
  summary.csv          outcome of every method and rule on every test panel
  contrasts.csv        the main method against every other method and rule
  configurations-<panel>.csv   mean tardiness by configuration
  runs.csv             every design run with its spending and outcomes
  usage.csv            spending by method
  report.md            the tables above in readable form
"""

import csv
import json

from rhca.util import write_json


def _number(value, digits=2):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _p(value):
    if value is None:
        return "-"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


def _summary_table(panel):
    # Shop sizes from small to large; the shapes of the tiny cases follow by name.
    sizes = sorted({size for row in panel["summary"] for size in row["by_size"]},
                   key=lambda size: ("SML".find(size) if size in ("S", "M", "L") else 3, size))
    parts = sorted({part for row in panel["summary"] for part in row["by_part"]})
    headers = ["Solver", "Rows", "Mean", "SD", "Median", "Best", "Worst", *sizes, *parts, "Tardy %", "Beat ref."]
    rows = []
    for row in sorted(panel["summary"], key=lambda r: r["mean"]):
        beat = "-" if row["kind"] != "method" or row["runs_better_than_reference"] is None \
            else f"{row['runs_better_than_reference']}/{row['runs']}"
        rows.append([row["label"], row["runs"], _number(row["mean"]), _number(row["sd"]),
                     _number(row["median"]), _number(row["best"]), _number(row["worst"]),
                     *[_number(row["by_size"].get(size)) for size in sizes],
                     *[_number(row["by_part"].get(part)) for part in parts],
                     _number(100 * row["tardy_share"], 1), beat])
    return _table(headers, rows)


def _contrast_table(rows, primary):
    headers = ["Compared with", "Rows", f"{primary} - other (min)", "Rel. %", "95% CI", "Test", "p", "Holm p",
               "A12", "Cases +/=/-"]
    body = []
    for row in rows:
        relative = None if row["relative_difference"] is None else 100 * row["relative_difference"]
        body.append([row["label"], f"{row['runs_a']} vs {row['runs_b']}", _number(row["difference"]),
                     _number(relative, 1), f"[{_number(row['ci95_low'])}, {_number(row['ci95_high'])}]",
                     row["test"], _p(row["p_value"]), _p(row["holm_p"]), _number(row["a12"]),
                     f"{row['cases_better']}/{row['cases_equal']}/{row['cases_worse']}"])
    return _table(headers, body)


def markdown(a):
    """The report of a stage as Markdown text."""
    labels = a["labels"]
    primary = labels.get(a["primary"], a["primary"])
    lock = a["protocol"]
    out = [f"# Report of the {a['stage']} stage", ""]
    if a["offline"]:
        out += ["**Offline stub.** The language model was replaced by random responders. The numbers "
                "check the pipeline and say nothing about any method.", ""]
    out += [f"- Namespace of the seeds: `{a['namespace']}`",
            f"- Design runs: {a['runs_complete']} complete of {a['runs_planned']} planned"]
    if lock["locked"]:
        out.append(f"- Protocol lock `{lock['lock_hash'][:16]}` of {lock['locked_at']}; the present source is "
                   + ("approved." if lock["source_is_approved"] else "**not approved**."))
        for amendment in lock["amendments"]:
            out.append(f"  - Amendment of {amendment['at']} ({len(amendment['files'])} files): {amendment['reason']}")
    else:
        out.append("- The protocol is not locked: this is development-stage material.")
    if a["missing_runs"]:
        shown = ", ".join(f"{m} {i}" for m, i in a["missing_runs"][:8])
        out.append(f"- **Incomplete**: {len(a['missing_runs'])} planned runs are missing ({shown}"
                   + (", ..." if len(a["missing_runs"]) > 8 else "") + ").")
    if a["evaluation_out_of_date"]:
        out.append("- **The evaluation is older than the design runs** for: "
                   + ", ".join(a["evaluation_out_of_date"]) + ". Run `evaluate` again.")
    out.append("")
    out += ["Outcomes are mean tardiness in minutes; every case counts once and lower is better. "
            "The rows of a method are its design runs, the rows of a rule its seeds; the starting program "
            "is the public program from which every design method starts. In a contrast, a "
            f"negative difference favours {primary}; A12 is the probability that a run of {primary} "
            "is better than a run of the other method. The interval comes from a two-level bootstrap over "
            "runs and cases. The p-value comes from the two-sided Mann-Whitney test on run-level outcomes "
            "(rank-sum); against a solver with a single row it comes from the exact two-sided sign test of "
            "the run-level outcomes against that value (sign). `Cases +/=/-` counts the cases on which the "
            f"mean result of {primary} is lower, equal or higher.", ""]
    for name, panel in a["panels"].items():
        title = "Main result" if panel["main"] else "Secondary result"
        out += [f"## {title}: panel `{name}` ({panel['cases']} cases)", ""]
        if panel["reference_rule"]:
            out += [f"Reference rule: {panel['reference_rule']} ({_number(panel['reference_mean'])} min). "
                    "`Beat ref.` counts the runs with a lower outcome than the reference rule.", ""]
        out += [_summary_table(panel), ""]
        if any(row["by_part"] for row in panel["summary"]):
            out += ["The columns after the sizes are the two parts of the panel: `unseen` holds the cases of the "
                    "scenarios that no method saw during design, `tight` the cases of the main scenarios with a "
                    "tighter due-date factor.", ""]
        failed = [(row["label"], row["failed_episodes"]) for row in panel["summary"] if row["failed_episodes"]]
        if failed:
            out += ["Failed test episodes (replaced by the worst result on the case): "
                    + ", ".join(f"{label} {count}" for label, count in failed) + ".", ""]
        family = [row for row in panel["contrasts"] if row["family"] == "primary"]
        other = [row for row in panel["contrasts"] if row["family"] == "secondary"]
        if family:
            out += [f"### Primary family ({len(family)} contrasts, Holm-adjusted)", "", _contrast_table(family, primary), ""]
        if other:
            out += ["### Other contrasts (not adjusted)", "", _contrast_table(other, primary), ""]
        friedman = panel["friedman"]
        if friedman["statistic"] is not None:
            ranks = sorted(friedman["mean_ranks"].items(), key=lambda item: item[1])
            out += [f"Friedman test over {friedman['blocks']} configurations: statistic "
                    f"{_number(friedman['statistic'])}, p = {_p(friedman['p_value'])}; Nemenyi critical "
                    f"difference {_number(friedman['critical_difference'])}. Mean ranks: "
                    + ", ".join(f"{labels.get(k, k)} {_number(v)}" for k, v in ranks) + ".", ""]
        if "bounds" in panel:
            b = panel["bounds"]
            out += [f"### Distance from the clairvoyant lower bound ({b['cases']} tiny cases)", "",
                    f"The bound is the dual bound of an offline model that knows all orders in advance "
                    f"(proven optimal for {b['bounds_proven_optimal']} cases; mean bound "
                    f"{_number(b['mean_bound_minutes'])} min). No online method can reach it in general.", "",
                    _table(["Solver", "Mean gap (min)", "Rows at the bound %", "Results below the bound"],
                           [[labels.get(r["solver"], r["solver"]), _number(r["mean_gap_minutes"]),
                             _number(100 * r["share_at_bound"], 1), r["below_bound"]]
                            for r in sorted(b["solvers"], key=lambda r: r["mean_gap_minutes"])]), ""]
    if a["usage"]:
        out += ["## Spending and program size by method (means over runs)", "",
                _table(["Method", "Runs", "Calls", "Output tokens", "Reasoning", "Truncated calls",
                        "Simulated orders", "Derived %", "Leaves", "Switches", "Model time (s)"],
                       [[labels[u["method"]], f"{u['runs']}/{u['planned_runs']}", _number(u["calls"], 1),
                         _number(u["output_tokens_charged"], 0), _number(u["reasoning_tokens"], 0),
                         u["truncated_calls"], _number(u["simulated_orders"], 0),
                         _number(100 * u["derived_share"], 1), _number(u["leaves"], 1),
                         _number(u["switches"], 1), _number(u["model_seconds"], 0)] for u in a["usage"]]), ""]
        stops = "; ".join(f"{labels[u['method']]}: " + ", ".join(f"{k} ({v})" for k, v in u["stopped"].items())
                          for u in a["usage"])
        out += [f"Stop reasons. {stops}.", ""]
    table = a["convergence_table"]
    if table["methods"]:
        out += ["## Design-time convergence", "",
                "Mean tardiness on the validation cases of the output of a run after a share of its "
                "simulation spending (means over runs). GPHH selects its output only at the end.", "",
                _table(["Method", *[f"{100 * f:g} %" for f in table["fractions"]]],
                       [[labels[row["method"]], *[_number(v) for v in row["values"]]] for row in table["methods"]]),
                ""]
    if a["tokens_by_role"]:
        limit = a["truncated_share_limit"]
        out += ["## Output tokens by role", "",
                _table(["Role", "Calls", "P50", "P95", "Max", "Reasoning %", "Truncated %", "Near limit %",
                        "P95 time (s)", "Suggested limit"],
                       [[role, t["calls"], _number(t["completion_p50"], 0), _number(t["completion_p95"], 0),
                         _number(t["completion_max"], 0), _number(100 * t["reasoning_share"], 1),
                         _number(100 * t["truncated_share"], 1), _number(100 * t["at_limit_share"], 1),
                         _number(t["seconds_p95"], 0), t["suggested_limit"]]
                        for role, t in a["tokens_by_role"].items()]), "",
                f"A role whose truncated share exceeds {100 * limit:g} % needs a higher request limit.", ""]
    for m in a["mechanism"]:
        out += [f"## Mechanism: {labels[m['method']]} ({m['runs']} runs, {m['rounds']} rounds)", "",
                f"- Children: {m['children'].get('unconditional', 0)} unconditional, "
                f"{m['children'].get('conditional', 0)} conditional.",
                f"- Promotions: {m['promotions']['unconditional']} unconditional, "
                f"{m['promotions']['conditional']} conditional, {m['promotions']['simplified']} simplified; "
                "by operator: " + (", ".join(f"{k} {v}" for k, v in sorted(m["promotions_by_operator"].items())) or "none") + ".",
                f"- Episodes: {m['episodes_simulated']} simulated, {m['episodes_derived']} derived by exact "
                f"equivalence ({_number(100 * m['derived_orders_share'], 1)} % of the orders).",
                f"- Simplification: {m['simplification']['accepted']} accepted of "
                f"{m['simplification']['candidates']} candidates in {m['simplification']['attempts']} attempts; "
                f"mean leaves of the final program {_number(m['final_leaves'], 1)}.", ""]
        if m["children"].get("conditional"):
            c1, c2 = m["coverage_and_screening_estimate"], m["coverage_and_validation_difference"]
            out += [_table(["Share of screening cases in which the condition switches", "Children",
                            "Never positive", "Reached validation", "Promoted", "Mean abs. estimate (min)"],
                           [[b["switching_cases_share"], b["children"], b["never_positive"], b["reached_validation"],
                             b["promoted"], _number(b["mean_absolute_estimate"], 3)] for b in m["coverage_bins"]]),
                    "",
                    f"Spearman correlation of the share of events with a positive condition with the absolute "
                    f"screening estimate: {_number(c1['rho'])} (n = {c1['n']}, p = {_p(c1['p_value'])}); with the "
                    f"validation difference: {_number(c2['rho'])} (n = {c2['n']}, p = {_p(c2['p_value'])}).", ""]
    pilot = a["pilot"]
    if pilot:
        out += ["## Pilot rules", ""]
        if pilot["components"]:
            out += ["A component is kept when the main method has a lower mean outcome than the ablation "
                    "without it and A12 exceeds 0.5.", "",
                    _table(["Ablation", f"{primary} - ablation (min)", "A12", "Visible effect"],
                           [[labels[c["ablation"]], _number(c["difference"]), _number(c["a12"]),
                             _number(c["visible_effect"])] for c in pilot["components"]]), ""]
        size = pilot["panel_size"]
        if size:
            out += [f"Size of the confirmatory panel: **{size['chosen']} cases per configuration** "
                    f"(target detectable difference {_number(size['target_difference'])} min).", "",
                    _table(["Cases per configuration", "Standard error (min)", "Detectable difference (min)", "Meets target"],
                           [[c["cases_per_configuration"], _number(c["standard_error"], 3),
                             _number(c["detectable_difference"], 3), _number(c["meets_target"])]
                            for c in size["candidates"]]), ""]
        else:
            out += ["The rule for the size of the confirmatory panel needs at least two runs per method "
                    "and two cases per configuration.", ""]
    d = a["deployment"]
    if d:
        out += [f"## Program for the readability analysis", "",
                f"Run {d['index']} of {primary} has the lowest mean tardiness on the validation cases "
                f"({_number(d['validation_mean_tardiness'])} min); the choice does not use a test panel. "
                f"Size: {d['complexity']['leaves']} leaves, {d['complexity']['switches']} switches.", "",
                "```json", json.dumps(d["program"], indent=2), "```", ""]
    return "\n".join(out)


def write(stage, analysis):
    """Store the analysis, the CSV tables and the report; returns the directory."""
    directory = stage.root / "analysis"
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "analysis.json", analysis)
    labels = analysis["labels"]
    summary, contrasts, configurations = [], [], []
    for name, panel in analysis["panels"].items():
        for row in panel["summary"]:
            summary.append([name, row["solver"], row["kind"], row["runs"], row["mean"], row["sd"], row["median"],
                            row["best"], row["worst"], row["tardy_share"], row["failed_episodes"],
                            json.dumps(row["by_size"], sort_keys=True), json.dumps(row["by_part"], sort_keys=True)])
        for row in panel["contrasts"]:
            contrasts.append([name, row["family"], analysis["primary"], row["method"], row["runs_a"], row["runs_b"],
                              row["mean_a"], row["mean_b"], row["difference"], row["relative_difference"],
                              row["ci95_low"], row["ci95_high"], row["test"], row["p_value"], row["holm_p"], row["a12"],
                              row["cases_better"], row["cases_equal"], row["cases_worse"]])
        solvers = list(panel["configurations"]["means"])
        for block in panel["configurations"]["names"]:
            configurations.append([name, block, *[panel["configurations"]["means"][s][block] for s in solvers]])
        _csv(directory / f"configurations-{name}.csv", ["panel", "configuration", *solvers],
             [row for row in configurations if row[0] == name])
    _csv(directory / "summary.csv",
         ["panel", "solver", "kind", "rows", "mean", "sd", "median", "best", "worst", "tardy_share",
          "failed_episodes", "mean_by_size", "mean_by_part"], summary)
    _csv(directory / "contrasts.csv",
         ["panel", "family", "method_a", "method_b", "runs_a", "runs_b", "mean_a", "mean_b", "a_minus_b",
          "relative_difference", "ci95_low", "ci95_high", "test", "p_value", "holm_p", "a12", "cases_better",
          "cases_equal", "cases_worse"], contrasts)
    outcomes = {}
    for name, panel in analysis["panels"].items():
        for row in panel["summary"]:
            if row["kind"] == "method":
                for index, value in row["outcomes"]:
                    outcomes[row["solver"], index, name] = value
    panels = list(analysis["panels"])
    runs = []
    for (method, index), record in sorted(stage.results().items()):
        runs.append([method, index, record["seed"], record["program_id"][:16], record["calls"],
                     record["tokens"]["output_tokens_charged"], record["tokens"]["reasoning_tokens"],
                     record["truncated_calls"], record["ledger"]["simulated_orders"],
                     record["ledger"]["derived_orders"], record["complexity"]["leaves"],
                     record["complexity"]["switches"], record.get("stopped"),
                     record["trajectory"][-1]["validation_mean_tardiness"],
                     *[outcomes.get((method, index, name)) for name in panels]])
    _csv(directory / "runs.csv",
         ["method", "run", "seed", "program", "calls", "output_tokens_charged", "reasoning_tokens",
          "truncated_calls", "simulated_orders", "derived_orders", "leaves", "switches", "stopped",
          "validation_mean_tardiness", *[f"outcome_{name}" for name in panels]], runs)
    fields = ["method", "runs", "planned_runs", "calls", "output_tokens_charged", "reasoning_tokens",
              "content_tokens", "prompt_tokens", "cached_prompt_tokens", "truncated_calls", "model_seconds",
              "simulated_orders", "derived_share", "leaves", "switches", "expression_nodes", "outputs"]
    _csv(directory / "usage.csv", fields, [[row[field] for field in fields] for row in analysis["usage"]])
    (directory / "report.md").write_text(markdown(analysis), encoding="utf8")
    if analysis["deployment"]:
        write_json(directory / "deployment_program.json", analysis["deployment"])
    return directory
