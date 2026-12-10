"""Evaluation of final programs and tuned rules on the test panels of a stage.

The final program of every complete design run, every tuned rule baseline and
the public starting program of the design methods are simulated once on every
case of every test panel. Episodes are cached as witnesses, so an evaluation
that is repeated or extended only simulates what is missing. Identical final
programs of different runs share their episodes.

``evaluation/<panel>.json`` holds, for every solver, the result of each case
in the order of ``cases``. A program that fails on a test case has no result
there (None); the analysis replaces it as described in rhca/study/analysis.py.
"""


from rhca.dsl.canonical import canonical
from rhca.dsl.program import SEED
from rhca.episode import run_episode
from rhca.search.evaluation import orders_of
from rhca.study import tuning
from rhca.util import json_digest, process_pool, read_json, write_json

FIELDS = ("z", "tardy", "events", "p95_ms", "decision_ms")
START = "Starting program"


def references():
    """Fixed programs that are evaluated next to the runs: {name: descriptor}."""
    return {START: {"program": canonical(SEED)}}


def case_info(spec):
    """Name and design factors of a case. The size comes from the name (tiny shapes)."""
    part, size = spec["instance_id"].split("-")[:2]
    p = spec["parameters"]
    return {"instance_id": spec["instance_id"], "part": part, "size": size, "scenario": p["scenario"],
            "load": p["load_ratio"], "relocation": p["relocation_multiplier"], "orders": orders_of(spec)}


def _episode(job):
    root, spec, desc = job
    row = run_episode(root, spec, desc, allow_invalid=True)
    return None if "invalid" in row else [row[field] for field in FIELDS]


def _table(root, solvers, cases, workers):
    """Results of every solver on every case: {key: {field: [per case]}}."""
    jobs = [(str(root), spec, desc) for desc in solvers.values() for spec in cases]
    # Long episodes first, so that the pool stays evenly loaded.
    order = sorted(range(len(jobs)), key=lambda i: -orders_of(jobs[i][1]))
    if workers > 1 and len(jobs) > 1:
        with process_pool(workers) as pool:
            rows = list(pool.map(_episode, [jobs[i] for i in order], chunksize=1))
    else:
        rows = [_episode(jobs[i]) for i in order]
    results = [None] * len(jobs)
    for index, row in zip(order, rows, strict=True):
        results[index] = row
    table = {}
    for number, key in enumerate(solvers):
        block = results[number * len(cases):(number + 1) * len(cases)]
        table[key] = {field: [None if row is None else row[i] for row in block] for i, field in enumerate(FIELDS)}
        table[key]["failed"] = [i for i, row in enumerate(block) if row is None]
    return table


def path(stage, panel, kind="results"):
    return stage.root / "evaluation" / (panel + ("" if kind == "results" else f"-{kind}") + ".json")


def evaluate(stage, *, workers=1, report=print):
    """Evaluate the complete design runs and the tuned rules on all test panels."""
    results = stage.results()
    solvers, runs, rules = {}, [], []
    for (method, index), record in sorted(results.items()):
        desc = {"program": record["program"]}
        key = json_digest(desc)
        solvers[key] = desc
        runs.append({"method": method, "index": index, "seed": record["seed"],
                     "program_id": record["program_id"], "solver": key})
    for rule, descriptors in tuning.solvers(stage.study).items():
        for desc in descriptors:
            key = json_digest(desc)
            solvers[key] = desc
            rules.append({"rule": rule, "parameters": desc["parameters"], "seed": desc["seed"], "solver": key})
    fixed = []
    for name, desc in references().items():
        key = json_digest(desc)
        solvers[key] = desc
        fixed.append({"name": name, "solver": key})
    out = {}
    for name, cases in stage.test_panels().items():
        table = _table(stage.root, solvers, cases, workers)
        record = {
            "stage": stage.name,
            "namespace": stage.namespace,
            "panel": name,
            "panel_sha256": json_digest(cases),
            "cases": [case_info(spec) for spec in cases],
            "runs": runs,
            "rules": rules,
            "references": fixed,
            "solvers": table,
        }
        write_json(path(stage, name), record)
        failed = sum(len(entry["failed"]) for entry in table.values())
        report(f"{name}: {len(cases)} cases, {len(runs)} design runs "
               f"({len({run['solver'] for run in runs})} distinct programs), "
               f"{len(rules)} rule rows, {failed} failed episodes")
        out[name] = record
    return out


def trajectories(stage, *, methods=None, workers=1, report=print):
    """Evaluate every program of the run trajectories on the first test panel.

    The result gives the test outcome of a run as a function of its spending
    (convergence curves). It is optional and costs about as many episodes per
    run as the run had different outputs.
    """
    name, cases = next(iter(stage.test_panels().items()))
    results = stage.results(methods)
    solvers = {}
    for record in results.values():
        for program in record["programs"].values():
            desc = {"program": program}
            solvers[json_digest(desc)] = desc
    table = _table(stage.root, solvers, cases, workers)

    def mean(program):
        values = table[json_digest({"program": program})]["z"]
        return None if any(v is None for v in values) else sum(values) / len(values)

    rows = [
        {"method": method, "index": index,
         "steps": [{**step, "test_mean_tardiness": mean(record["programs"][step["program"]])}
                   for step in record["trajectory"]]}
        for (method, index), record in sorted(results.items())
    ]
    record = {"stage": stage.name, "panel": name, "panel_sha256": json_digest(cases), "runs": rows}
    write_json(path(stage, name, "trajectories"), record)
    report(f"{name}: trajectories of {len(rows)} runs, {len(solvers)} distinct programs")
    return record


def load(stage, panel):
    """The stored evaluation of a test panel; raises ``FileNotFoundError`` when it is missing."""
    file = path(stage, panel)
    if not file.exists():
        raise FileNotFoundError(f"{file} is missing: run `python -m rhca.cli evaluate --stage {stage.name}`")
    return read_json(file)
