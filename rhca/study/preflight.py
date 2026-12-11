"""Checks before a stage is run on a machine.

The offline part compares the environment with the pinned dependencies,
checks that file locks work in the directory of the run, regenerates a
sample of registered cases and looks for the calibrated and tuned inputs.
The online part asks the provider once with a minimal request and then
executes one complete round of the main method with real requests, which
gives the latency and the token use of every role at the configured
reasoning effort. Its files stay under ``runs/preflight`` and are never
part of a stage; on a cluster, run it on a compute node, where the design
jobs will run.
"""

import os
import platform
import time
from importlib import metadata

from filelock import FileLock, Timeout

from rhca.config import ROOT, raw
from rhca.episode import instance
from rhca.llm import LiveClient, provider, read_key
from rhca.llm.transport import probe
from rhca.search import pce
from rhca.search.common import Run
from rhca.search.evaluation import Evaluator
from rhca.study import exact, protocol, tuning
from rhca.study.benchmark import REGISTERED, calibration_is_current, design_digest, panel
from rhca.study.runner import open_stage
from rhca.util import read_json, seed_for, usable_cpus, write_json

NAMES = {"numpy": "numpy", "scipy": "scipy", "PyYAML": "PyYAML", "filelock": "filelock",
         "matplotlib": "matplotlib", "pytest": "pytest"}


def _check(rows, name, function):
    try:
        rows.append({"check": name, "ok": True, "detail": str(function())})
    except Exception as exc:  # a failed check is a finding, not a crash
        rows.append({"check": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"[:300]})


def _dependencies():
    wanted = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf8").splitlines():
        if "==" in line and not line.lstrip().startswith("#"):
            name, version = line.strip().split("==")
            wanted[name] = version
    different = [f"{name} {metadata.version(NAMES.get(name, name))} (pinned {version})"
                 for name, version in wanted.items() if metadata.version(NAMES.get(name, name)) != version]
    if different:
        raise ValueError("versions differ from requirements.txt: " + ", ".join(different))
    return ", ".join(f"{name} {version}" for name, version in wanted.items())


def _python():
    version = platform.python_version()
    if not version.startswith("3.13."):
        raise ValueError(f"Python {version}; the study is pinned to Python 3.13")
    return f"Python {version} on {platform.platform(terse=True)}, {usable_cpus()} usable CPUs"


def _cases():
    registry = read_json(ROOT / "configs" / "panels.json")
    if registry["design_sha256"] != design_digest():
        raise ValueError("configs/panels.json belongs to another benchmark design")
    checked = 0
    for name in REGISTERED:
        stored = {entry["instance_id"]: entry for entry in registry["panels"][name]}
        cases = panel(name)
        for spec in (cases[0], cases[len(cases) // 2], cases[-1]):
            if instance(spec)[1] != stored[spec["instance_id"]]["data_sha256"]:
                raise ValueError(f"case {spec['instance_id']} is generated differently on this machine")
            checked += 1
    return f"{checked} registered cases regenerated with identical data"


def _inputs():
    if not calibration_is_current():
        raise ValueError("configs/calibration.json belongs to another benchmark design")
    _, reference = tuning.tuned()
    bounds = exact.bounds()
    return f"calibration current, rules tuned (reference {reference}), {len(bounds)} tiny bounds"


def _locks(root):
    """File locks of the cache and of the runs must exclude a second holder."""
    path = os.path.join(root, "locks", "preflight.lock")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    first, second = FileLock(path), FileLock(path)
    try:
        first.acquire(timeout=10)
    except Timeout:
        raise ValueError(f"no lock can be taken in {root}: use a directory on another file system") from None
    try:
        try:
            second.acquire(timeout=0.5)
        except Timeout:
            pass
        else:
            second.release()
            raise ValueError(f"a held lock in {root} does not exclude a second holder")
    finally:
        first.release()
    return f"locks work in {os.path.abspath(root)}"


def _protocol():
    state = protocol.state()
    if not state["locked"]:
        return "not locked (development stage)"
    if not state["source_is_approved"]:
        raise ValueError("the source differs from the locked protocol")
    return f"locked {state['lock_hash'][:16]}, {len(state['amendments'])} amendments"


def offline_checks(root="runs/preflight"):
    rows = []
    _check(rows, "python", _python)
    _check(rows, "dependencies", _dependencies)
    _check(rows, "file locks", lambda: _locks(root))
    _check(rows, "registered cases", _cases)
    _check(rows, "calibrated inputs", _inputs)
    _check(rows, "protocol", _protocol)
    return rows


def online_checks(root, workers=1):
    """Key file, one minimal request and one complete round of the main method."""
    rows, calls = [], []
    p = provider()

    def key():
        read_key(p)
        return f"one key in the file named by {p.key_file_variable}"

    _check(rows, "key file", key)
    if not rows[-1]["ok"]:
        return rows, calls

    def minimal():
        result = probe(p)
        return (f"{result['catalog']['name']}: {result['seconds']:.1f} s, "
                f"{result['completion_tokens']} output tokens ({result['reasoning_tokens']} reasoning)")

    _check(rows, "minimal request", minimal)
    if not rows[-1]["ok"]:
        return rows, calls

    def round_of_main_method():
        # A stage of its own: never analysed, and its namespace is the directory name.
        study = raw("study.yaml")
        study = {**study, "stages": {**study["stages"], "preflight": {"test_panels": [], "runs": {}}}}
        stage = open_stage("preflight", root, study=study)
        entry = stage.method(stage.study["analysis"]["primary"])
        caps = entry["settings"]["caps"]
        budget = {"calls": 3, "output_tokens": 3 * max(caps.values()), "simulated_orders": 40000}
        evaluator = Evaluator(stage.root, budget["simulated_orders"], workers=workers)
        started = time.time()
        # Every preflight asks afresh: a new run directory, so no sealed answer is reused.
        name = time.strftime("run-%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{os.getpid()}"
        try:
            run = Run(stage.root / "design" / "preflight" / name, "preflight",
                      {**entry["settings"], "rounds": 1}, seed_for(f"{stage.namespace}/preflight"), budget,
                      LiveClient(p), evaluator, stage.design_cases())
            record = pce.run(run)
        finally:
            evaluator.close()
        calls.extend(record["charges"])
        first = read_json(run.directory / "records" / "round-001.json")
        compiled = sum("target" in edit for edit in first["edits"])
        return (f"{record['calls']} requests, {compiled} of {len(first['edits'])} edits compiled, "
                f"{record['ledger']['simulated_orders']} simulated orders, {time.time() - started:.0f} s in total")

    _check(rows, "one round of the main method", round_of_main_method)
    return rows, calls


def preflight(root, *, offline=False, workers=1):
    """Run the checks and store them in ``<root>/preflight.json``."""
    rows, calls = offline_checks(root), []
    if not offline:
        more, calls = online_checks(root, workers)
        rows += more
    record = {
        "llm": {k: v for k, v in raw("study.yaml")["llm"].items() if k != "key_file_variable"},
        "checks": rows,
        "calls": [{k: c[k] for k in ("call", "role", "seconds", "max_tokens", "completion_tokens",
                                       "reasoning_tokens", "content_tokens", "prompt_tokens",
                                       "cached_prompt_tokens", "finish_reason", "attempts")} for c in calls],
        "passed": all(row["ok"] for row in rows),
    }
    write_json(os.path.join(root, "preflight.json"), record)
    return record
