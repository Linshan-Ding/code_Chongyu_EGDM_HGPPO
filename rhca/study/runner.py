"""Stages of the study and the execution of design runs.

  stage         language model            test panels
  pilot         provider                  pilot
  confirmatory  provider, needs the lock  confirmatory, generalisation, tiny
  smoke         offline stub              small pilot cases, tiny

All stages design on the development and validation panels. A stage keeps
its files under one root:

  episodes/, locks/                     witnesses shared by all runs of the stage
  design/<method>/run-<index>/          run.json, calls/, records/, result.json
  evaluation/<panel>.json               final programs and rules on a test panel
  analysis/                             tables, report and verification

A design run is identified by (method, index). Its seed derives from the
namespace of the stage: the name of the root directory, or the hash of the
protocol lock in the confirmatory stage. A run that is started again resumes
from its sealed calls and cached episodes, so every command can be repeated
after an interruption.
"""

import platform
import sys
import time
import traceback
from concurrent.futures import as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock, Timeout

from rhca import search
from rhca.config import ROOT, raw
from rhca.llm import CallFailed, LiveClient, ReplayClient, provider
from rhca.search import stubs
from rhca.search.common import Run
from rhca.search.evaluation import Evaluator
from rhca.study import protocol
from rhca.study.benchmark import panel
from rhca.util import process_pool, read_json, seed_for, usable_cpus, write_json

STAGES = ("pilot", "confirmatory", "smoke")
DESIGN_PANELS = ("development", "validation")


class StudyError(RuntimeError):
    """A step of the study cannot be carried out as requested."""


@dataclass(frozen=True)
class Stage:
    name: str
    root: Path
    namespace: str
    study: dict

    @property
    def settings(self):
        return self.study["stages"][self.name]

    @property
    def offline(self):
        return bool(self.settings.get("offline"))

    def _restrict(self, cases):
        sizes = self.settings.get("sizes")
        return [spec for spec in cases if sizes is None or spec["parameters"]["scale"] in sizes]

    def design_cases(self):
        return {name: self._restrict(panel(name)) for name in DESIGN_PANELS}

    def test_panels(self):
        """Cases of the test panels by name; the first panel carries the main result."""
        return {
            name: self._restrict(panel(name, lock_hash=self.namespace) if name == "confirmatory" else panel(name))
            for name in self.settings["test_panels"]
        }

    def method(self, name):
        """The resolved entry of a method with the budget of this stage."""
        study = self.study
        if "budget" in self.settings:
            study = {**study, "budget": self.settings["budget"]}
        return search.method(name, study)

    def tasks(self, methods=None):
        """All design runs of the stage as (method, index), in a fixed order."""
        names = search.methods(self.study)
        for name in methods or ():
            if name not in names:
                raise StudyError(f"unknown method {name!r}")
        out = []
        for name in names:
            if methods and name not in methods:
                continue
            count = self.settings["runs"][self.method(name)["role"]]
            out += [(name, index) for index in range(count)]
        return out

    def directory(self, method, index):
        return self.root / "design" / method / f"run-{index:02d}"

    def seed(self, method, index):
        return seed_for(f"{self.namespace}/design/{method}/{index}")

    def results(self, methods=None):
        """Final records of the complete design runs: {(method, index): record}."""
        out = {}
        for method, index in self.tasks(methods):
            path = self.directory(method, index) / "result.json"
            if path.exists():
                out[method, index] = read_json(path)
        return out


def open_stage(name, root=None, *, study=None):
    """A stage by name. The confirmatory stage needs an approved protocol lock."""
    if name not in STAGES:
        raise StudyError(f"unknown stage {name!r}; stages: {', '.join(STAGES)}")
    study = study or raw("study.yaml")
    root = Path(root) if root else ROOT / "runs" / name
    if name == "confirmatory":
        namespace = protocol.require_lock()["lock_hash"]
    else:
        namespace = root.resolve().name
    return Stage(name, root, namespace, study)


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _provenance(directory, entry):
    """Append one execution to the provenance list of a run directory."""
    path = directory / "provenance.json"
    entries = read_json(path) if path.exists() else []
    entries.append(entry)
    write_json(path, entries)


def environment():
    import numpy
    import scipy

    return {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(terse=True)}


def design_run(stage, method, index, *, workers=1, concurrency=4, replay=False):
    """Execute one design run and return its final record.

    A complete run is not executed again unless ``replay`` is set; a replay
    reads sealed answers only and must reproduce every stored record. Returns
    None when another process holds the run.
    """
    entry = stage.method(method)
    directory = stage.directory(method, index)
    directory.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(directory / ".lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return None
    try:
        result = directory / "result.json"
        if result.exists() and not replay:
            return read_json(result)
        if not entry["uses_llm"]:
            client = None
        elif replay:
            if not (directory / "run.json").exists():
                raise StudyError(f"{method} run {index} has not been started: nothing to replay")
            client = ReplayClient(read_json(directory / "run.json")["client"])
        elif stage.offline:
            client = stubs.client()
        else:
            client = LiveClient(provider(**entry["llm"]))
        evaluator = Evaluator(stage.root, entry["budget"]["simulated_orders"], workers=workers)
        started = time.time()
        note = {"at": _now(), "replay": bool(replay), "source_sha256": protocol.source_hash(),
                **environment()}
        try:
            try:
                run = Run(directory, method, entry["settings"], stage.seed(method, index),
                          entry["budget"], client, evaluator, stage.design_cases(), concurrency=concurrency)
            except ValueError as exc:
                if "Immutable record changed" not in str(exc):
                    raise
                raise StudyError(
                    f"{directory} was created with other settings, cases or model: "
                    "use another --root for the changed study, or remove the old stage directory") from None
            record = search.algorithms()[entry["algorithm"]](run)
            note.update(status="complete", seconds=round(time.time() - started, 1))
            return record
        except BaseException as exc:
            note.update(status=f"{type(exc).__name__}: {exc}"[:300], seconds=round(time.time() - started, 1))
            raise
        finally:
            evaluator.close()
            _provenance(directory, note)
    finally:
        lock.release()


def _task(job):
    name, root, study, method, index, workers, concurrency = job
    started = time.time()
    try:
        # A worker opens the stage itself: the lock is checked in every process.
        stage = open_stage(name, root, study=study)
        record = design_run(stage, method, index, workers=workers, concurrency=concurrency)
    except (CallFailed, StudyError, protocol.ProtocolError) as exc:
        return method, index, f"stopped ({exc})"[:400], time.time() - started
    except Exception as exc:  # reported per run; the other runs go on
        directory = Path(root) / "design" / method / f"run-{index:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "error.log").write_text(traceback.format_exc(), encoding="utf8")
        return method, index, f"failed ({type(exc).__name__}: {exc})"[:400], time.time() - started
    if record is None:
        return method, index, "busy (another process holds this run)", time.time() - started
    return method, index, "complete", time.time() - started


def workers_per_run(jobs, workers, cpus):
    """Simulation processes of one design run when ``jobs`` runs execute at the same time."""
    workers = max(1, int(workers))
    return workers if jobs <= 1 else max(1, min(workers, cpus // jobs))


def design(stage, tasks, *, jobs=1, workers=1, concurrency=4, report=print):
    """Execute design runs, ``jobs`` at a time. Returns the list of (method, index, status).

    ``workers`` simulation processes serve each run. With several runs at a
    time the number is reduced so that all runs together use no more
    processes than the CPUs this process may use.
    """
    jobs = max(1, min(int(jobs), len(tasks) or 1))
    workers = workers_per_run(jobs, workers, usable_cpus())
    payload = [(stage.name, str(stage.root), stage.study, method, index, workers, concurrency)
               for method, index in tasks]
    done = []

    def finished(item):
        method, index, status, seconds = item
        done.append((method, index, status))
        report(f"{method} run {index}: {status} [{seconds:.0f} s]")

    if jobs <= 1 or len(payload) <= 1:
        for job in payload:
            finished(_task(job))
    else:
        with process_pool(jobs) as pool:
            for future in as_completed([pool.submit(_task, job) for job in payload]):
                finished(future.result())
    return sorted(done)


def status(stage):
    """Progress of the stage by method: planned, complete and started runs."""
    rows = []
    for name in search.methods(stage.study):
        tasks = stage.tasks([name])
        if not tasks:
            continue
        complete = started = calls = orders = 0
        for method, index in tasks:
            directory = stage.directory(method, index)
            if (directory / "result.json").exists():
                record = read_json(directory / "result.json")
                complete += 1
                calls += record["calls"]
                orders += record["ledger"]["simulated_orders"]
            elif (directory / "run.json").exists():
                started += 1
        rows.append({"method": name, "role": stage.method(name)["role"], "planned": len(tasks),
                     "complete": complete, "started": started,
                     "mean_calls": calls / complete if complete else None,
                     "mean_simulated_orders": orders / complete if complete else None})
    return rows


def slurm_script(stage, *, parallel=16, cpus=2, hours=48, python=None, partition=None):
    """Text of a Slurm array job that executes every design run of the stage as one task."""
    count = len(stage.tasks())
    root = stage.root.resolve()
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=rhca-{stage.name}",
        f"#SBATCH --array=0-{count - 1}%{parallel}",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --time={hours}:00:00",
        f"#SBATCH --output={root}/slurm/%A_%a.log",
    ]
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    lines += [
        "",
        "# One array task is one design run. A task that is started again resumes its run.",
        f"# Before submission: mkdir -p {root}/slurm  (Slurm does not create the log directory).",
        "# The node needs outbound HTTPS to the language-model endpoint, and the variable",
        f"# {stage.study['llm']['key_file_variable']} must name the key file.",
        f"cd {ROOT}",
        f"{python or sys.executable} -m rhca.cli design --stage {stage.name} --root {root} \\",
        "    --task $SLURM_ARRAY_TASK_ID --workers $SLURM_CPUS_PER_TASK",
        "",
    ]
    return "\n".join(lines)
