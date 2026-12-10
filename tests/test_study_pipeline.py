"""The study pipeline on a small offline stage: design, evaluation, analysis, report, verification."""

import csv
import re
import shutil
from copy import deepcopy
from types import SimpleNamespace

import pytest

from rhca import cli
from rhca.config import raw
from rhca.llm import CallFailed, StubClient
from rhca.search import stubs
from rhca.study import analysis, evaluation, panels, protocol, report, runner
from rhca.study.benchmark import case_spec
from rhca.study.benchmark import panel as registered_panel
from rhca.study.protocol import ProtocolError
from rhca.study.verify import verify
from rhca.util import read_json, write_json
from tests.conftest import tiny_cases

METHODS = ("pce", "pce-u-only", "eoh", "gphh")


def small_study():
    """The registered study, reduced to four methods and a few seconds per run."""
    study = deepcopy(raw("study.yaml"))
    study["methods"] = {name: study["methods"][name] for name in METHODS}
    study["methods"]["pce"]["settings"].update(
        edits=3, screening={"cases": 4, "keep": 3}, refinement={"cases": 4, "keep": 2}, simplify_every=2)
    study["methods"]["eoh"]["settings"].update(population=2)
    study["methods"]["gphh"]["settings"].update(population=8, elites=2, tournament=3, batch=4, finalists=3)
    stage = {"test_panels": ["pilot", "tiny"], "runs": {"primary": 2, "ablation": 2, "baseline": 1, "supplementary": 0},
             "budget": {"calls": 8, "output_tokens": 100000, "simulated_orders": 3000}}
    study["stages"] = {"smoke": {**stage, "offline": True}, "pilot": dict(stage),
                       "confirmatory": {**stage, "test_panels": ["confirmatory"]}}
    study["analysis"].update(family=["pce-u-only", "eoh", "gphh"], bootstrap_samples=400)
    return study


def small_panel(name, *, lock_hash=None):
    if name == "development":
        return tiny_cases("development", 8, 2)
    if name == "validation":
        return tiny_cases("validation", 10)
    if name == "pilot":
        return tiny_cases("pilot", 10, 2)
    if name == "tiny":
        return registered_panel("tiny")[:6]
    if name == "confirmatory":
        return [case_spec("confirmatory", "S", "D1", 0.9, 0.5, i, due_factor=[1.5, 1.9], orders=8,
                          namespace=lock_hash) for i in range(2)]
    raise ValueError(name)


@pytest.fixture(scope="module")
def patched():
    patch = pytest.MonkeyPatch()
    patch.setattr(runner, "panel", small_panel)
    yield patch
    patch.undo()


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory, patched):
    stage = runner.open_stage("smoke", tmp_path_factory.mktemp("first") / "smoke", study=small_study())
    lines = []
    done = runner.design(stage, stage.tasks(), report=lines.append)
    evaluation.evaluate(stage, report=lines.append)
    curves = evaluation.trajectories(stage, methods=["pce"], report=lines.append)
    result = analysis.analyze(stage)
    directory = report.write(stage, result)
    check = verify(stage, report=lines.append)
    return SimpleNamespace(stage=stage, done=done, analysis=result, directory=directory, check=check,
                           curves=curves, lines=lines)


def test_every_planned_run_completes(pipeline):
    stage = pipeline.stage
    assert stage.tasks() == [("pce", 0), ("pce", 1), ("pce-u-only", 0), ("pce-u-only", 1), ("eoh", 0), ("gphh", 0)]
    assert pipeline.done == [(method, index, "complete") for method, index in sorted(stage.tasks())]
    results = stage.results()
    assert set(results) == set(stage.tasks())
    seeds = {key: record["seed"] for key, record in results.items()}
    assert len(set(seeds.values())) == 6 and seeds["pce", 1] == stage.seed("pce", 1)
    assert stage.namespace == "smoke"
    for (method, index), record in results.items():
        identity = read_json(stage.directory(method, index) / "run.json")
        assert identity["budget"] == record["budget"] == stage.method(method)["budget"]
        assert identity["client"] == (None if method == "gphh" else {"source": "offline-stub", "stub": "default"})
        assert record["calls"] <= 8 and record["ledger"]["simulated_orders"] <= 3000
        assert len(record["charges"]) == record["calls"]
        assert list(record["programs"]) == list(dict.fromkeys(step["program"] for step in record["trajectory"]))
        assert record["trajectory"][-1]["validation_mean_tardiness"] is not None
        provenance = read_json(stage.directory(method, index) / "provenance.json")
        assert provenance[0]["status"] == "complete" and provenance[0]["replay"] is False
    assert results["gphh", 0]["budget"]["calls"] == 0
    # A complete run is not executed again.
    again = runner.design(stage, [("eoh", 0)], report=lambda line: None)
    assert again == [("eoh", 0, "complete")]
    assert len(read_json(stage.directory("eoh", 0) / "provenance.json")) == 2  # first execution and the replay


def test_evaluation_covers_every_solver_and_case(pipeline):
    stage = pipeline.stage
    for name, cases in (("pilot", 24), ("tiny", 6)):
        record = evaluation.load(stage, name)
        assert len(record["cases"]) == cases and record["panel"] == name
        assert [(run["method"], run["index"]) for run in record["runs"]] == sorted(stage.tasks())
        assert [rule["rule"] for rule in record["rules"]] == ["Fixed-ATC", "Periodic-ATC", "Urgent-ATC",
                                                              "RH-ALNS", "RH-ALNS", "RH-ALNS"]
        assert [reference["name"] for reference in record["references"]] == ["Starting program"]
        keys = {entry["solver"] for kind in ("runs", "rules", "references") for entry in record[kind]}
        assert set(record["solvers"]) == keys
        for entry in record["solvers"].values():
            assert len(entry["z"]) == cases and entry["failed"] == []
            assert all(z >= 0 for z in entry["z"]) and all(0 <= t <= 1 for t in entry["tardy"])
    info = evaluation.load(stage, "pilot")["cases"][0]
    assert info == {"instance_id": "pilot-S-D1-090-050-00", "part": "pilot", "size": "S", "scenario": "D1",
                    "load": 0.9, "relocation": 0.5, "orders": 10}
    assert evaluation.load(stage, "tiny")["cases"][0]["size"] == "T1"
    with pytest.raises(FileNotFoundError, match="evaluate"):
        evaluation.load(stage, "generalisation")


def test_trajectories_give_the_test_result_of_every_output(pipeline):
    curves = pipeline.curves
    results = pipeline.stage.results()
    assert [(run["method"], run["index"]) for run in curves["runs"]] == [("pce", 0), ("pce", 1)]
    main = {row["solver"]: row for row in pipeline.analysis["panels"]["pilot"]["summary"]}
    for run in curves["runs"]:
        record = results[run["method"], run["index"]]
        assert [step["program"] for step in run["steps"]] == [step["program"] for step in record["trajectory"]]
        assert all(step["test_mean_tardiness"] is not None for step in run["steps"])
        outcome = dict(main["pce"]["outcomes"])[run["index"]]
        assert run["steps"][-1]["test_mean_tardiness"] == pytest.approx(outcome)


def test_analysis_of_the_main_panel(pipeline):
    a = pipeline.analysis
    assert a["stage"] == "smoke" and a["offline"] and a["runs_complete"] == a["runs_planned"] == 6
    assert a["missing_runs"] == [] and a["evaluation_out_of_date"] == []
    main = a["panels"]["pilot"]
    assert main["main"] and main["cases"] == 24 and main["reference_rule"] in ("Urgent-ATC", "Fixed-ATC",
                                                                              "Periodic-ATC", "RH-ALNS")
    rows = {row["solver"]: row for row in main["summary"]}
    assert set(rows) == {*METHODS, "Fixed-ATC", "Periodic-ATC", "Urgent-ATC", "RH-ALNS", "Starting program"}
    assert rows["pce"]["runs"] == 2 and rows["RH-ALNS"]["runs"] == 3 and rows["Urgent-ATC"]["runs"] == 1
    assert rows["pce"]["kind"] == "method" and rows["RH-ALNS"]["kind"] == "rule"
    assert rows["Starting program"]["kind"] == "reference" and rows["Starting program"]["runs"] == 1
    assert rows["pce"]["mean"] == pytest.approx(sum(v for _, v in rows["pce"]["outcomes"]) / 2)
    assert set(rows["pce"]["by_size"]) == {"S"} and rows["pce"]["failed_episodes"] == 0
    assert 0 <= rows["pce"]["runs_better_than_reference"] <= 2
    family = [row for row in main["contrasts"] if row["family"] == "primary"]
    assert [row["method"] for row in family] == ["pce-u-only", "eoh", "gphh"]
    for row in family:
        assert row["family_size"] == 3 and row["p_value"] <= row["holm_p"] <= 1.0
        assert row["ci95_low"] <= row["ci95_high"] and 0.0 <= row["a12"] <= 1.0
        assert row["difference"] == pytest.approx(rows["pce"]["mean"] - rows[row["method"]]["mean"])
    assert all(row["test"] == ("sign" if row["runs_b"] == 1 else "rank-sum") for row in main["contrasts"])
    secondary = {row["method"]: row for row in main["contrasts"] if row["family"] == "secondary"}
    assert set(secondary) == {"Fixed-ATC", "Periodic-ATC", "Urgent-ATC", "RH-ALNS", "Starting program"}
    assert secondary["Urgent-ATC"]["test"] == "sign" and secondary["RH-ALNS"]["test"] == "rank-sum"
    assert secondary["Starting program"]["holm_p"] is None
    assert len(main["configurations"]["names"]) == 12 and main["friedman"]["blocks"] == 12
    assert set(main["friedman"]["mean_ranks"]) == set(rows)


def test_analysis_of_the_tiny_panel_and_the_bounds(pipeline):
    tiny = pipeline.analysis["panels"]["tiny"]
    assert not tiny["main"] and all(row["family"] == "secondary" for row in tiny["contrasts"])
    bounds = tiny["bounds"]
    assert bounds["cases"] == 6 and len(bounds["solvers"]) == 9
    assert all(row["below_bound"] == 0 and row["mean_gap_minutes"] >= 0 for row in bounds["solvers"])


def test_usage_mechanism_and_pilot_rules(pipeline):
    a = pipeline.analysis
    usage = {row["method"]: row for row in a["usage"]}
    assert set(usage) == set(METHODS) and usage["pce"]["runs"] == usage["pce"]["planned_runs"] == 2
    assert usage["gphh"]["calls"] == 0 and usage["eoh"]["calls"] > 0
    assert 0 <= usage["pce"]["derived_share"] < 1
    assert set(a["tokens_by_role"]) >= {"diagnosis", "design"}
    mechanism = {row["method"]: row for row in a["mechanism"]}
    assert set(mechanism) == {"pce", "pce-u-only"}
    assert mechanism["pce"]["children"]["conditional"] > 0
    assert "conditional" not in mechanism["pce-u-only"]["children"]
    assert sum(b["children"] for b in mechanism["pce"]["coverage_bins"]) == mechanism["pce"]["children"]["conditional"]
    assert mechanism["pce"]["rounds"] >= 2
    pilot = a["pilot"]
    assert [c["ablation"] for c in pilot["components"]] == ["pce-u-only"]
    assert pilot["panel_size"]["chosen"] in (2, 3, 4) and pilot["panel_size"]["contrasts"] == ["pce-u-only"]
    deployment = a["deployment"]
    results = pipeline.stage.results()
    best = min((0, 1), key=lambda i: (results["pce", i]["validation_mean_tardiness"], i))
    assert deployment["index"] == best and deployment["program"] == results["pce", best]["program"]
    assert set(a["convergence"]) == set(METHODS)


def test_report_and_tables_are_written(pipeline):
    directory = pipeline.directory
    text = (directory / "report.md").read_text(encoding="utf8")
    for part in ("# Report of the smoke stage", "Offline stub", "## Main result: panel `pilot` (24 cases)",
                 "### Primary family (3 contrasts, Holm-adjusted)", "Friedman test over 12 configurations",
                 "Distance from the clairvoyant lower bound", "## Spending and program size by method",
                 "## Output tokens by role", "## Mechanism: PCE", "## Pilot rules", "## Program for the readability analysis"):
        assert part in text, part
    assert not re.search(r"\bnan\b", text, re.IGNORECASE)
    with (directory / "runs.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["method"], row["run"]) for row in rows] == [(m, str(i)) for m, i in sorted(pipeline.stage.tasks())]
    assert all(float(row["outcome_pilot"]) >= 0 and float(row["outcome_tiny"]) >= 0 for row in rows)
    with (directory / "contrasts.csv").open(encoding="utf8") as stream:
        contrasts = list(csv.DictReader(stream))
    assert sum(row["family"] == "primary" for row in contrasts) == 3
    for name in ("analysis.json", "summary.csv", "usage.csv", "configurations-pilot.csv", "configurations-tiny.csv",
                 "deployment_program.json", "verification.json"):
        assert (directory / name).is_file(), name
    assert read_json(directory / "analysis.json")["panels"]["pilot"]["cases"] == 24


def test_verification_passes_on_the_untouched_stage(pipeline):
    check = pipeline.check
    assert check["verified"] and check["problems"] == []
    assert check["counts"]["design_runs_replayed"] == 6
    assert check["counts"]["test_episodes_replayed"] == (24 + 6) * len(evaluation.load(pipeline.stage, "pilot")["solvers"])
    assert check["counts"]["causality_checks"] >= 2 and check["counts"]["tiny_results_checked"] > 0
    assert check["counts"]["registered_cases_checked"] == sum(read_json(panels.PATH)["cases"].values())


def test_verification_finds_changed_records(pipeline, tmp_path, patched, monkeypatch):
    root = tmp_path / "smoke"
    shutil.copytree(pipeline.stage.root, root)
    stage = runner.open_stage("smoke", root, study=small_study())
    quiet = dict(report=lambda line: None)
    assert verify(stage, **quiet)["verified"]
    # A changed final record.
    path = stage.directory("eoh", 0) / "result.json"
    record = read_json(path)
    write_json(path, {**record, "fitness": record["fitness"] - 1.0})
    # A changed evaluation value.
    table = evaluation.load(stage, "pilot")
    key = table["rules"][0]["solver"]
    table["solvers"][key]["z"][3] += 0.5
    write_json(evaluation.path(stage, "pilot"), table)
    # A result below a clairvoyant bound.
    tiny = evaluation.load(stage, "tiny")
    tiny["solvers"][key]["z"][1] = -1.0
    write_json(evaluation.path(stage, "tiny"), tiny)
    # A registered case with other data.
    registry = read_json(panels.PATH)
    registry["panels"]["development"][5]["data_sha256"] = "0" * 64
    write_json(tmp_path / "panels.json", registry)
    monkeypatch.setattr(panels, "PATH", tmp_path / "panels.json")
    problems = verify(stage, **quiet)["problems"]
    assert any("panel development: 1 cases differ" in p for p in problems)
    assert any(p.startswith("design run eoh 0") for p in problems)
    assert any("panel pilot" in p and "disagrees with the replayed schedule" in p for p in problems)
    assert any("below the clairvoyant lower bound" in p for p in problems)
    assert not any(p.startswith("design run pce") for p in problems)


def test_a_second_execution_reproduces_the_design_runs(pipeline, tmp_path, patched):
    stage = runner.open_stage("smoke", tmp_path / "smoke", study=small_study())
    runner.design(stage, [("pce", 0), ("gphh", 0)], report=lambda line: None)
    first = pipeline.stage.results()
    assert stage.results(["pce", "gphh"]) == {key: first[key] for key in (("pce", 0), ("gphh", 0))}
    for name in ("round-001.json", "round-002.json"):
        assert read_json(stage.directory("pce", 0) / "records" / name) == \
            read_json(pipeline.stage.directory("pce", 0) / "records" / name)
    # Another directory name is another namespace, hence other seeds.
    other = runner.open_stage("smoke", tmp_path / "again", study=small_study())
    assert other.namespace == "again" and other.seed("pce", 0) != stage.seed("pce", 0)


def test_an_interrupted_run_resumes_to_the_same_result(pipeline, tmp_path, patched, monkeypatch):
    stage = runner.open_stage("smoke", tmp_path / "smoke", study=small_study())
    table, calls = stubs.responders(), []

    def failing(role):
        def respond(packet, rng):
            calls.append(role)
            if len(calls) > 3:
                raise CallFailed("provider unavailable")
            return table[role](packet, rng)
        return respond

    monkeypatch.setattr(runner.stubs, "client", lambda: StubClient({role: failing(role) for role in table}))
    lines = []
    assert runner.design(stage, [("eoh", 0)], report=lines.append)[0][2].startswith("stopped (")
    assert not (stage.directory("eoh", 0) / "result.json").exists() and "provider unavailable" in lines[0]
    assert runner.status(stage)[2] == {"method": "eoh", "role": "baseline", "planned": 1, "complete": 0,
                                       "started": 1, "mean_calls": None, "mean_simulated_orders": None}
    monkeypatch.undo()
    assert runner.design(stage, [("eoh", 0)], report=lines.append) == [("eoh", 0, "complete")]
    assert stage.results(["eoh"])["eoh", 0] == pipeline.stage.results()["eoh", 0]
    notes = read_json(stage.directory("eoh", 0) / "provenance.json")
    assert [note["status"].split(":")[0] for note in notes] == ["CallFailed", "complete"]


def test_a_stage_with_other_settings_refuses_an_existing_directory(pipeline, patched):
    study = small_study()
    study["stages"]["smoke"]["budget"]["simulated_orders"] = 2000
    stage = runner.open_stage("smoke", pipeline.stage.root, study=study)
    path = stage.directory("gphh", 0) / "result.json"
    stored = path.read_text()
    path.unlink()
    try:
        status = runner.design(stage, [("gphh", 0)], report=lambda line: None)[0][2]
    finally:
        path.write_text(stored)
    assert status.startswith("stopped (") and "other settings" in status


def test_provider_stage_without_a_key_stops_and_sends_nothing(tmp_path, patched, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_KEY_FILE", raising=False)
    stage = runner.open_stage("pilot", tmp_path / "pilot", study=small_study())
    assert not stage.offline and stage.namespace == "pilot"
    status = runner.design(stage, [("eoh", 0)], report=lambda line: None)[0][2]
    assert status.startswith("stopped (") and "DEEPSEEK_KEY_FILE" in status
    attempts = [read_json(path) for path in (stage.directory("eoh", 0) / "calls").glob("*/attempt-*.json")]
    assert attempts and all(attempt["status"] == "rejected" for attempt in attempts)
    assert read_json(stage.directory("eoh", 0) / "run.json")["client"]["reasoning_effort"] == "max"
    with pytest.raises(runner.StudyError, match="unknown stage"):
        runner.open_stage("final", tmp_path)
    with pytest.raises(runner.StudyError, match="unknown method"):
        stage.tasks(["nothing"])


def test_confirmatory_stage_derives_from_the_lock(tmp_path, patched, monkeypatch):
    tree = tmp_path / "tree"
    for name in ("rhca/a.py", "docs/protocol.md"):
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text("1\n")
    monkeypatch.setattr(protocol, "ROOT", tree)
    monkeypatch.setattr(protocol, "LOCK", tree / "protocol.lock.json")
    study = small_study()
    with pytest.raises(ProtocolError, match="needs the protocol lock"):
        runner.open_stage("confirmatory", tmp_path / "confirmatory", study=study)
    lock = protocol.lock()
    stage = runner.open_stage("confirmatory", tmp_path / "confirmatory", study=study)
    assert stage.namespace == lock["lock_hash"] and not stage.offline
    assert stage.seed("pce", 0) != runner.open_stage("pilot", tmp_path / "confirmatory", study=study).seed("pce", 0)
    cases = stage.test_panels()["confirmatory"]
    assert cases == small_panel("confirmatory", lock_hash=lock["lock_hash"])
    assert cases[0]["seed"] != small_panel("confirmatory", lock_hash="0" * 64)[0]["seed"]
    # A change of the locked source closes the stage until it is amended.
    (tree / "rhca/a.py").write_text("2\n")
    with pytest.raises(ProtocolError, match="differs from the approved protocol"):
        runner.open_stage("confirmatory", tmp_path / "confirmatory", study=study)
    assert runner.design(stage, [("gphh", 0)], report=lambda line: None)[0][2].startswith("stopped (the source differs")
    protocol.amend("The constant in a.py was corrected; the change does not affect any design run.")
    assert runner.open_stage("confirmatory", tmp_path / "confirmatory", study=study).namespace == lock["lock_hash"]


def test_slurm_script_has_one_task_per_design_run(pipeline):
    text = runner.slurm_script(pipeline.stage, parallel=3, cpus=2, hours=12, python="python3", partition="cpu")
    assert "#SBATCH --array=0-5%3" in text and "#SBATCH --cpus-per-task=2" in text
    assert "#SBATCH --partition=cpu" in text and "--task $SLURM_ARRAY_TASK_ID" in text
    assert f"--stage smoke --root {pipeline.stage.root.resolve()}" in text and "DEEPSEEK_KEY_FILE" in text
    assert f"mkdir -p {pipeline.stage.root.resolve()}/slurm" in text


def test_summary_table_shows_the_parts_of_a_panel():
    row = {"label": "PCE", "kind": "method", "runs": 2, "mean": 1.0, "sd": 0.1, "median": 1.0, "best": 0.9,
           "worst": 1.1, "by_size": {"S": 1.0}, "by_part": {"tight": 1.5, "unseen": 0.5}, "tardy_share": 0.3,
           "runs_better_than_reference": 1}
    text = report._summary_table({"summary": [row]})
    assert "| S | tight | unseen |" in text and "| 1.50 | 0.50 |" in text
    text = report._summary_table({"summary": [{**row, "by_part": {}}]})
    assert "tight" not in text
    sizes = {"L": 3.0, "M": 2.0, "S": 1.0, "T1": 0.5}
    text = report._summary_table({"summary": [{**row, "by_size": sizes, "by_part": {}}]})
    assert "| S | M | L | T1 |" in text and "| 1.00 | 2.00 | 3.00 | 0.50 |" in text


def test_parallel_design_runs_share_the_usable_cpus():
    assert runner.workers_per_run(1, 7, 8) == 7          # one run at a time keeps what was asked for
    assert runner.workers_per_run(4, 7, 8) == 2
    assert runner.workers_per_run(22, 63, 64) == 2
    assert runner.workers_per_run(16, 2, 8) == 1          # never fewer than one process per run
    assert runner.workers_per_run(3, 0, 8) == 1


def test_command_line_reports_status_and_protocol_errors(pipeline, capsys, monkeypatch, tmp_path):
    assert cli.main(["status", "--stage", "smoke", "--root", str(pipeline.stage.root)]) is None
    out = capsys.readouterr().out
    assert "stage smoke" in out and "pce " in out and "complete 2/2" in out
    monkeypatch.setattr(protocol, "LOCK", tmp_path / "none.json")
    assert cli.main(["status", "--stage", "confirmatory"]) == 2
    assert "needs the protocol lock" in capsys.readouterr().err
    assert cli.main(["lock", "--amend", "--reason", "short"]) == 2
