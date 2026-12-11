"""Verification of a stage from its sealed records.

  design runs   every complete run is executed again with sealed answers only;
                each record it writes must equal the stored one, and its
                spending must stay within the registered budget;
  answers       outside the smoke stage every sealed answer must come from the
                provider (a stub answer is never accepted);
  schedules     the stored actions of every test episode are executed on a
                fresh simulator and must give the stored order-level results;
  causality     final programs must take the same decisions when the orders
                after a cut-off are changed (no use of unreleased orders);
  bounds        no simulated schedule of a tiny case may be better than its
                clairvoyant lower bound;
  panels        every registered case still generates the registered data,
                the evaluations belong to the panels of the stage, and in the
                confirmatory stage the present source is the approved one.

``verify`` returns a dictionary with the counts of every check and a list of
problems; the stage is verified when that list is empty.
"""


from rhca import search
from rhca.episode import prefix_equal, replay
from rhca.study import evaluation, exact, panels as registry, protocol
from rhca.study.runner import design_run, open_stage
from rhca.util import json_digest, process_pool, read_json, write_json


def _replay_run(job):
    name, root, study, method, index = job
    stage = open_stage(name, root, study=study)
    directory = stage.directory(method, index)
    stored = read_json(directory / "result.json")
    try:
        record = design_run(stage, method, index, replay=True)
    except Exception as exc:  # every failure of a replay is a finding
        return method, index, f"{type(exc).__name__}: {exc}"[:300]
    if record is None:
        return method, index, "the run is held by another process"
    if record != stored:
        return method, index, "the replayed result differs from the stored result"
    budget = stage.method(method)["budget"]
    if record["budget"] != budget:
        return method, index, "the run was executed with another budget than the registered one"
    if record["calls"] > budget["calls"] or record["ledger"]["simulated_orders"] > budget["simulated_orders"] \
            or record["tokens"]["output_tokens_charged"] > budget["output_tokens"]:
        return method, index, "the spending exceeds the budget"
    sealed = sorted(path.parent.name for path in (directory / "calls").glob("*/response.json"))
    if sorted(charge["call"] for charge in record["charges"]) != sealed:
        return method, index, "the sealed calls do not match the charged calls"
    sources = {charge["source"] for charge in record["charges"]}
    if sources - ({"offline-stub"} if stage.offline else {"provider"}):
        return method, index, f"answers from {sorted(sources)} are not accepted in this stage"
    return method, index, None


def _replay_episode(job):
    root, spec, desc, expected = job
    try:
        row = replay(root, spec, desc)
    except FileNotFoundError:
        return f"{spec['instance_id']}: the witness of the episode is missing (`evaluate` simulates it again)"
    except Exception as exc:
        return f"{spec['instance_id']}: {type(exc).__name__}: {exc}"[:300]
    if row["z"] != expected:
        return f"{spec['instance_id']}: the evaluation table disagrees with the replayed schedule"
    return None


def _causal(job):
    desc, spec = job
    try:
        prefix_equal(desc, spec)
    except Exception as exc:
        return f"{spec['instance_id']}: {type(exc).__name__}: {exc}"[:300]
    return None


def _map(function, jobs, workers):
    if workers > 1 and len(jobs) > 1:
        with process_pool(workers) as pool:
            return list(pool.map(function, jobs, chunksize=4))
    return [function(job) for job in jobs]


def verify(stage, *, workers=1, causality_cases=2, report=print):
    """Run all checks of the stage; returns the verification record."""
    problems = []
    counts = {}
    if stage.name == "confirmatory":
        protocol.require_lock()
    results = stage.results()
    # -- registered cases -------------------------------------------------
    try:
        counts["registered_cases_checked"] = sum(registry.check(workers)["cases"].values())
    except ValueError as exc:
        problems.append(str(exc))
    # -- design runs ------------------------------------------------------
    jobs = [(stage.name, str(stage.root), stage.study, method, index) for method, index in sorted(results)]
    outcomes = _map(_replay_run, jobs, workers)
    counts["design_runs_replayed"] = len(outcomes)
    problems += [f"design run {method} {index}: {problem}" for method, index, problem in outcomes if problem]
    report(f"design runs replayed: {len(outcomes)}")
    # -- test episodes ----------------------------------------------------
    panels = stage.test_panels()
    programs = {}
    counts["test_episodes_replayed"] = 0
    for name, cases in panels.items():
        try:
            record = evaluation.load(stage, name)
        except FileNotFoundError as exc:
            problems.append(str(exc))
            continue
        if record["panel_sha256"] != json_digest(cases):
            problems.append(f"panel {name}: the evaluation belongs to other cases")
            continue
        known = {(run["method"], run["index"]): run["program_id"] for run in record["runs"]}
        if known != {key: value["program_id"] for key, value in results.items()}:
            problems.append(f"panel {name}: the evaluation does not cover the present design runs")
        solvers = {}
        for run in record["runs"]:
            solvers[run["solver"]] = {"program": results[run["method"], run["index"]]["program"]} \
                if (run["method"], run["index"]) in results else None
        for rule in record["rules"]:
            solvers[rule["solver"]] = {"rule": rule["rule"], "parameters": rule["parameters"], "seed": rule["seed"]}
        fixed = evaluation.references()
        for reference in record["references"]:
            solvers[reference["solver"]] = fixed.get(reference["name"])
        jobs = []
        for key, desc in solvers.items():
            if desc is None or json_digest(desc) != key:
                problems.append(f"panel {name}: solver {key[:12]} does not match its descriptor")
                continue
            if "program" in desc:
                programs[key] = desc
            entry = record["solvers"][key]
            jobs += [(str(stage.root), spec, desc, entry["z"][i]) for i, spec in enumerate(cases)
                     if i not in entry["failed"]]
        found = [problem for problem in _map(_replay_episode, jobs, workers) if problem]
        counts["test_episodes_replayed"] += len(jobs)
        problems += [f"panel {name}: {problem}" for problem in found]
        if name == "tiny":
            bounds = exact.bounds()
            below = 0
            for key, entry in record["solvers"].items():
                for case, z in zip(record["cases"], entry["z"], strict=True):
                    if z is not None and z < bounds[case["instance_id"]]["lower_bound"] - 1e-6:
                        below += 1
            counts["tiny_results_checked"] = sum(len(e["z"]) for e in record["solvers"].values())
            if below:
                problems.append(f"panel tiny: {below} simulated results are below the clairvoyant lower bound")
        report(f"panel {name}: {len(jobs)} schedules replayed")
    # -- causality --------------------------------------------------------
    if panels:
        cases = next(iter(panels.values()))
        step = max(1, len(cases) // max(1, causality_cases))
        sample = cases[::step][:causality_cases]
        jobs = [(desc, spec) for desc in programs.values() for spec in sample]
        found = [problem for problem in _map(_causal, jobs, workers) if problem]
        counts["causality_checks"] = len(jobs)
        problems += [f"causality: {problem}" for problem in found]
        report(f"causality checks: {len(jobs)}")
    record = {
        "stage": stage.name,
        "namespace": stage.namespace,
        "protocol": protocol.state(),
        "methods": sorted({method for method, _ in results}),
        "registered_methods": search.methods(stage.study),
        "counts": counts,
        "problems": problems,
        "verified": not problems,
    }
    write_json(stage.root / "analysis" / "verification.json", record)
    return record
