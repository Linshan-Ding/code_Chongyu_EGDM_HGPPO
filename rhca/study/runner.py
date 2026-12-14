"""Stages of the study and the execution of design runs.

  stage         language model            test panels
  confirmatory  provider, needs the lock  confirmatory, generalisation, tiny
  smoke         offline stub              small tuning cases, small tiny cases

The confirmatory stage is the study. The smoke stage checks the whole
pipeline offline; the tuning panel stands in for the confirmatory panel,
which cannot be generated before the lock. All stages design on the
development and validation panels. A stage keeps its files under one root:

  episodes/, locks/                     witnesses shared by all runs of the stage
  design/<method>/run-<index>/          run.json, calls/, records/, result.json
  evaluation/<panel>.json               final programs and rules on a test panel
  analysis/                             tables, report and verification

A design run is identified by (method, index). Its seed derives from the
namespace of the stage: the name of the root directory, or the hash of the
protocol lock in the confirmatory stage. A run that is started again resumes
from its sealed calls and cached episodes, so every command can be repeated
after an interruption. On a cluster the runs are split into shards with a
fixed assignment (``shard``); every batch job executes the runs of one shard
at the same time, since a run spends most of its time waiting for answers.
"""

import platform
import shlex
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

STAGES = ("confirmatory", "smoke")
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

    @property
    def batch_id(self):
        path = self.root / "batch.json"
        if not path.exists():
            return None
        batch = read_json(path)
        if batch["namespace"] != self.namespace or batch["tasks"] != [list(t) for t in self.tasks()]:
            raise StudyError("batch manifest differs from the locked namespace or task matrix")
        if batch["source_sha256"] != protocol.source_hash():
            raise StudyError("batch manifest differs from the deployed source")
        return batch["batch_id"]

    def client_identity(self, method):
        entry = self.method(method)
        if not entry["uses_llm"]:
            return None
        if self.offline:
            return stubs.client().identity()
        return LiveClient(provider(**entry["llm"]), batch_id=self.batch_id).identity()

    def check_run(self, method, index):
        """Reject a cached result or replay from another model, seed or batch."""
        path = self.directory(method, index) / "run.json"
        if not path.exists():
            return
        entry = self.method(method)
        expected = {"method": method, "seed": self.seed(method, index),
                    "settings": entry["settings"], "budget": entry["budget"],
                    "client": self.client_identity(method)}
        stored = read_json(path)
        if any(stored.get(key) != value for key, value in expected.items()):
            raise StudyError(f"{method} {index}: stored run has other settings or differs from the registered model/batch")

    def results(self, methods=None):
        """Final records of the complete design runs: {(method, index): record}."""
        out = {}
        for method, index in self.tasks(methods):
            path = self.directory(method, index) / "result.json"
            if path.exists():
                self.check_run(method, index)
                out[method, index] = read_json(path)
        return out


def open_stage(name, root=None, *, study=None):
    """A stage of the study configuration by name. The confirmatory stage needs an approved lock."""
    study = study or raw("study.yaml")
    if name not in study["stages"]:
        raise StudyError(f"unknown stage {name!r}; stages: {', '.join(study['stages'])}")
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
        stage.check_run(method, index)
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
            client = LiveClient(provider(**entry["llm"]), batch_id=stage.batch_id)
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


def weight(stage, method):
    """Relative simulation work of a design run of ``method`` (its simulation budget)."""
    return stage.method(method)["budget"]["simulated_orders"]


def shard(stage, tasks, index, count):
    """The tasks of shard ``index`` (0 to ``count`` - 1): a fixed, balanced assignment.

    Tasks are taken in decreasing order of their simulation budget, runs of
    the same index of all methods next to each other, and each goes to the
    shard with the least work so far (ties to the lowest shard). Every shard
    so gets a similar amount of simulation and a mix of methods, and the
    assignment depends only on the configured runs.
    """
    if not 0 <= index < count:
        raise StudyError(f"shard {index} does not exist: shards are numbered from 0 to {count - 1}")
    position = {task: number for number, task in enumerate(tasks)}
    order = sorted(tasks, key=lambda task: (-weight(stage, task[0]), task[1], position[task]))
    loads, members = [0] * count, [[] for _ in range(count)]
    for task in order:
        target = min(range(count), key=lambda k: (loads[k], k))
        loads[target] += weight(stage, task[0])
        members[target].append(task)
    return sorted(members[index], key=position.__getitem__)


def design(stage, tasks, *, jobs=1, workers=1, concurrency=4, report=print):
    """Execute design runs, ``jobs`` at a time. Returns the list of (method, index, status).

    ``workers`` simulation processes serve each run, at most as many as the
    CPUs this process may use. A run that uses a language model waits for
    answers most of the time, so runs at the same time may together have more
    processes than CPUs.
    """
    jobs = max(1, min(int(jobs), len(tasks) or 1))
    workers = max(1, min(int(workers), usable_cpus()))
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


def _sbatch_header(name, *, cpus, memory_gb, hours, log, partition, array=None):
    lines = ["#!/bin/bash", f"#SBATCH --job-name={name}"]
    if array:
        lines.append(f"#SBATCH --array={array}")
    lines += [
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --mem={memory_gb}G",
        f"#SBATCH --time={hours}:00:00",
        f"#SBATCH --output={log}.out",
        f"#SBATCH --error={log}.err",
    ]
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    return lines


def _preamble(stage, python, *, key):
    variable = stage.study["llm"]["key_file_variable"]
    check = [
        f': "${{{variable}:?set {variable} to the path of the key file before sbatch}}"',
        f'[ -r "${variable}" ] || {{ echo "the key file named by {variable} cannot be read" >&2; exit 2; }}',
    ] if key else []
    if key and stage.study["llm"].get("backend") == "codex-exec":
        check = [
            'if [ -z "${RHCA_CODEX_QUEUE:-}" ]; then',
            '  command -v "${RHCA_CODEX_EXECUTABLE:-codex}" >/dev/null || '
            '{ echo "Codex CLI or RHCA_CODEX_QUEUE is required" >&2; exit 2; }',
            'fi',
        ]
    return [
        "",
        "set -u",
        *check,
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1",
        f"cd {shlex.quote(str(ROOT))}",
        f"PYTHON={shlex.quote(python or sys.executable)}",
        f"ROOT={shlex.quote(str(stage.root.resolve()))}",
    ]


def slurm_scripts(stage, *, shards=10, cpus=6, workers=None, memory_gb=24, hours=72, partition=None,
                  python=None, attempts=8, pause_minutes=20, finish_cpus=40, finish_memory_gb=64,
                  finish_hours=48):
    """Texts of two batch scripts: ``design.sbatch`` (a job array) and ``finish.sbatch``.

    Every array task executes the runs of one shard at the same time and
    starts the design command again while runs are incomplete, so a run that
    stopped on a provider failure resumes after a pause. The finish job
    checks that every run is complete, evaluates the test panels with the
    convergence trajectories, writes the analysis, verifies the stage from
    its records and packs the results.
    """
    tasks = stage.tasks()
    sizes = [len(shard(stage, tasks, k, shards)) for k in range(shards)]
    logs = stage.root.resolve() / "slurm"
    workers = workers or cpus
    design_lines = _sbatch_header(f"rhca-{stage.name}", cpus=cpus, memory_gb=memory_gb, hours=hours,
                                  log=logs / "design-%A_%a", partition=partition, array=f"0-{shards - 1}")
    design_lines += [
        "",
        f"# {len(tasks)} design runs in {shards} shards of {min(sizes)} to {max(sizes)} runs. Each array",
        "# task executes the runs of its shard at the same time (a run waits for the language",
        f"# model most of the time); each run has up to {workers} simulation processes.",
        "# Submit from the login node with the key variable set:  sbatch design.sbatch",
        *_preamble(stage, python, key=not stage.offline),
        f"for attempt in $(seq 1 {attempts}); do",
        f'    "$PYTHON" -m rhca.cli design --stage {stage.name} --root "$ROOT" \\',
        f'        --shard "$SLURM_ARRAY_TASK_ID/{shards}" --jobs 0 --workers {workers}',
        "    code=$?",
        '    [ "$code" -eq 0 ] && exit 0',
        '    [ "$code" -eq 2 ] && exit 2   # the stage cannot be opened (protocol or setup): no retry',
        f'    [ "$attempt" -lt {attempts} ] && echo "attempt $attempt: runs incomplete, '
        f'next attempt in {pause_minutes} min" >&2 && sleep {60 * pause_minutes}',
        "done",
        "exit 1",
        "",
    ]
    finish_lines = _sbatch_header(f"rhca-{stage.name}-finish", cpus=finish_cpus, memory_gb=finish_memory_gb,
                                  hours=finish_hours, log=logs / "finish-%j", partition=partition)
    finish_lines += [
        "",
        "# After the design array: evaluation, analysis, verification and a packed copy of the results.",
        "# Submit when `status` shows every run complete, or chain it:",
        "#   sbatch --dependency=afterany:<array job id> finish.sbatch",
        "# No language model is asked: the verification replays the sealed answers.",
        *_preamble(stage, python, key=False),
        "set -e",
        f'"$PYTHON" -m rhca.cli status --stage {stage.name} --root "$ROOT" --require-complete',
        f'"$PYTHON" -m rhca.cli evaluate --stage {stage.name} --root "$ROOT" --trajectories --workers {finish_cpus}',
        f'"$PYTHON" -m rhca.cli analyze --stage {stage.name} --root "$ROOT"',
        f'"$PYTHON" -m rhca.cli verify --stage {stage.name} --root "$ROOT" --workers {finish_cpus}',
        f'tar czf "$ROOT/../{stage.name}-results.tar.gz" -C "$ROOT" analysis evaluation design',
        f'echo "packed: $ROOT/../{stage.name}-results.tar.gz"',
        "",
    ]
    return {"design.sbatch": "\n".join(design_lines), "finish.sbatch": "\n".join(finish_lines)}
