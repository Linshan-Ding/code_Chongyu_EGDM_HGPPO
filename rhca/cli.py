"""Command-line entry of the study: ``python -m rhca.cli <command>``.

Preparation (development stage, no language model):
  calibrate   calibrate the benchmark with rule baselines
  panels      register the case panels, or check them with --check
  bounds      lower bounds of the tiny cases by the offline MILP
  tune        tune the rule baselines on the tuning panel

A stage (pilot, confirmatory or smoke):
  preflight   check the machine and the provider
  design      execute design runs (resumable; --task for one run of a job array)
  evaluate    final programs and tuned rules on the test panels
  analyze     statistics, tables and report
  verify      replay the stage from its sealed records
  status      progress of the design runs
  slurm       print a job-array script for the design runs

Protocol:
  lock        lock the protocol, or record an amendment with --amend
  smoke       the whole pipeline offline with a stub model
"""

import argparse
import os
import sys

from rhca.util import usable_cpus


def _calibrate(args):
    from rhca.study import calibration

    record = calibration.calibrate(args.root, args.workers)
    calibration.save(record)
    chosen = record["chosen"]
    print(f"loads {chosen['loads']}, due factor {chosen['due_factor']}, "
          f"reference {calibration.rule_name(chosen['reference_rule'])}, "
          f"short orders {chosen['short_orders']}, meets targets: {record['meets_targets']}")


def _panels(args):
    from rhca.study import panels

    registry = panels.check(args.workers) if args.check else panels.save(args.workers)
    print(("checked " if args.check else "registered ")
          + ", ".join(f"{name}: {count}" for name, count in registry["cases"].items()))


def _bounds(args):
    from rhca.study import exact

    record = exact.compute(args.workers)
    print(f"{len(record['cases'])} tiny cases, optimum proven for {record['proven_optimal']}")


def _tune(args):
    from rhca.study import tuning

    record = tuning.tune(args.root, args.workers)
    tuning.save(record)
    for rule, entry in record["rules"].items():
        print(f"{rule}: {entry['parameters']}, mean tardiness {entry['mean_tardiness']:.2f} min")
    print(f"reference rule: {record['reference']}")


def _stage(args):
    from rhca.study.runner import open_stage

    return open_stage(args.stage, args.root)


def _preflight(args):
    from rhca.study.preflight import preflight

    record = preflight(args.root, offline=args.offline, workers=args.workers)
    for row in record["checks"]:
        print(("ok      " if row["ok"] else "FAILED  ") + f"{row['check']}: {row['detail']}")
    for call in record["calls"]:
        print(f"  {call['call']}: {call['seconds']:.0f} s, {call['completion_tokens']} of {call['max_tokens']} "
              f"output tokens ({call['reasoning_tokens']} reasoning), finish {call['finish_reason']}")
    return 0 if record["passed"] else 1


def _design(args):
    from rhca.study.runner import design

    stage = _stage(args)
    tasks = stage.tasks(args.methods.split(",") if args.methods else None)
    if args.task is not None:
        if not 0 <= args.task < len(tasks):
            raise SystemExit(f"--task must be from 0 to {len(tasks) - 1}")
        tasks = [tasks[args.task]]
    done = design(stage, tasks, jobs=args.jobs, workers=args.workers, concurrency=args.concurrency)
    complete = sum(status == "complete" for _, _, status in done)
    print(f"{complete} of {len(done)} design runs complete")
    return 0 if complete == len(done) else 1


def _evaluate(args):
    from rhca.study import evaluation

    stage = _stage(args)
    evaluation.evaluate(stage, workers=args.workers)
    if args.trajectories:
        evaluation.trajectories(stage, methods=args.methods.split(",") if args.methods else None,
                                workers=args.workers)


def _analyze(args):
    from rhca.study import analysis, report

    stage = _stage(args)
    directory = report.write(stage, analysis.analyze(stage))
    print(f"report: {directory / 'report.md'}")


def _verify(args):
    from rhca.study.verify import verify

    record = verify(_stage(args), workers=args.workers)
    for problem in record["problems"]:
        print("PROBLEM  " + problem)
    print("verified" if record["verified"] else f"{len(record['problems'])} problems")
    return 0 if record["verified"] else 1


def _status(args):
    from rhca.study import protocol
    from rhca.study.runner import status

    stage = _stage(args)
    state = protocol.state()
    print(f"stage {stage.name}, root {stage.root}, namespace {stage.namespace[:16]}, "
          + (f"locked {state['lock_hash'][:16]}" if state["locked"] else "protocol not locked"))
    for row in status(stage):
        calls = "-" if row["mean_calls"] is None else f"{row['mean_calls']:.0f}"
        orders = "-" if row["mean_simulated_orders"] is None else f"{row['mean_simulated_orders']:.0f}"
        print(f"{row['method']:20s} {row['role']:14s} complete {row['complete']}/{row['planned']}, "
              f"started {row['started']}, mean calls {calls}, mean simulated orders {orders}")


def _slurm(args):
    from rhca.study.runner import slurm_script

    stage = _stage(args)
    text = slurm_script(stage, parallel=args.parallel, cpus=args.cpus, hours=args.hours,
                        partition=args.partition)
    if args.output:
        with open(args.output, "w", encoding="utf8", newline="\n") as stream:
            stream.write(text)
        (stage.root / "slurm").mkdir(parents=True, exist_ok=True)  # Slurm does not create it
        print(f"written: {args.output}")
    else:
        print(text)


def _lock(args):
    from rhca.study import exact, panels, protocol, tuning
    from rhca.study.benchmark import calibration_is_current, design

    if args.amend:
        record = protocol.amend(args.reason or "")
        print(f"amendment {len(record['amendments'])} recorded; lock hash unchanged: {record['lock_hash'][:16]}")
        return

    def calibration():
        if not calibration_is_current():
            raise protocol.ProtocolError("configs/calibration.json belongs to another benchmark design")

    def panel_size():
        cases = design()["panels"]["confirmatory"]["cases"]
        if not 2 <= cases <= 4:
            raise protocol.ProtocolError("the confirmatory panel needs 2 to 4 cases per configuration")

    record = protocol.lock(checks=(calibration, panel_size, lambda: panels.check(args.workers),
                                   tuning.tuned, exact.bounds))
    print(f"locked: {record['lock_hash']}")
    if record["git"] and not record["git"]["clean"]:
        print("warning: the working tree has uncommitted changes; commit them together with the lock")
    print("commit protocol.lock.json before the confirmatory stage is started")


def _smoke(args):
    from rhca.study import analysis, evaluation, report
    from rhca.study.runner import design, open_stage
    from rhca.study.verify import verify

    stage = open_stage("smoke", args.root)
    tasks = stage.tasks(args.methods.split(",") if args.methods else None)
    done = design(stage, tasks, jobs=args.jobs, workers=args.workers)
    if any(status != "complete" for _, _, status in done):
        return 1
    evaluation.evaluate(stage, workers=max(args.workers, args.jobs))
    evaluation.trajectories(stage, methods=[stage.study["analysis"]["primary"]], workers=max(args.workers, args.jobs))
    directory = report.write(stage, analysis.analyze(stage))
    record = verify(stage, workers=max(args.workers, args.jobs))
    for problem in record["problems"]:
        print("PROBLEM  " + problem)
    print(f"report: {directory / 'report.md'}")
    print("smoke run verified" if record["verified"] else "smoke run NOT verified")
    return 0 if record["verified"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rhca.cli", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    workers = max(1, usable_cpus() - 1)

    def command(name, run, text, *, stage=False, pool=True):
        p = commands.add_parser(name, help=text)
        p.set_defaults(run=run)
        if stage:
            p.add_argument("--stage", required=True, choices=("pilot", "confirmatory", "smoke"))
            p.add_argument("--root", default=None, help="directory of the stage (default runs/<stage>)")
        if pool:
            p.add_argument("--workers", type=int, default=workers, help="simulation processes")
        return p

    p = command("calibrate", _calibrate, "calibrate the benchmark with rule baselines")
    p.add_argument("--root", default="runs/calibration", help="cache directory of the episodes")

    p = command("panels", _panels, "register the case panels (configs/panels.json)")
    p.add_argument("--check", action="store_true", help="compare with the stored registry instead of writing it")

    command("bounds", _bounds, "lower bounds of the tiny cases by the offline MILP")

    p = command("tune", _tune, "tune the rule baselines on the tuning panel (configs/tuned_rules.json)")
    p.add_argument("--root", default="runs/tuning", help="cache directory of the episodes")

    p = command("preflight", _preflight, "check the machine, the inputs and the provider")
    p.add_argument("--root", default="runs/preflight")
    p.add_argument("--offline", action="store_true", help="skip the requests to the provider")

    p = command("design", _design, "execute design runs of a stage", stage=True)
    p.set_defaults(workers=1)
    p.add_argument("--methods", default=None, help="comma-separated method names (default: all)")
    p.add_argument("--task", type=int, default=None, help="execute only this run of the stage (job arrays)")
    p.add_argument("--jobs", type=int, default=1,
                   help="design runs executed at the same time; the simulation processes per run "
                        "are reduced so that all runs fit the usable CPUs")
    p.add_argument("--concurrency", type=int, default=4, help="simultaneous requests of one design run")

    p = command("evaluate", _evaluate, "evaluate final programs and tuned rules on the test panels", stage=True)
    p.add_argument("--trajectories", action="store_true",
                   help="also evaluate every intermediate output of the runs (convergence curves)")
    p.add_argument("--methods", default=None, help="methods of --trajectories (default: all)")

    command("analyze", _analyze, "statistics, tables and report of a stage", stage=True, pool=False)
    command("verify", _verify, "replay a stage from its sealed records", stage=True)
    command("status", _status, "progress of the design runs of a stage", stage=True, pool=False)

    p = command("slurm", _slurm, "print a Slurm job-array script for the design runs", stage=True, pool=False)
    p.add_argument("--parallel", type=int, default=16, help="array tasks running at the same time")
    p.add_argument("--cpus", type=int, default=2, help="CPUs per task")
    p.add_argument("--hours", type=int, default=48)
    p.add_argument("--partition", default=None)
    p.add_argument("--output", default=None, help="write the script to this file")

    p = command("lock", _lock, "lock the protocol, or record an amendment")
    p.add_argument("--amend", action="store_true", help="approve the present source as an amendment")
    p.add_argument("--reason", default=None, help="reason of the amendment")

    p = command("smoke", _smoke, "run the whole pipeline offline with a stub model")
    p.set_defaults(workers=1)
    p.add_argument("--root", default=None, help="directory of the smoke stage (default runs/smoke)")
    p.add_argument("--jobs", type=int, default=workers, help="design runs executed at the same time")
    p.add_argument("--methods", default=None, help="comma-separated method names (default: all)")

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except Exception as exc:
        from rhca.study.protocol import ProtocolError
        from rhca.study.runner import StudyError

        if isinstance(exc, (ProtocolError, StudyError, FileNotFoundError)):
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    try:
        code = main()
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader of a pipe (head, less) closed it early; point stdout at the
        # null device so that the interpreter does not report it again at exit.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        code = 1
    sys.exit(code)
