"""Rebuild the published scheduling study and paper analysis without model services."""

import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for setting in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[setting] = "1"

from filelock import FileLock

from agent.paper.storage import write_json
from reproducibility.release import (
    ARCHIVE,
    DEFAULT_OUTPUT,
    DEFAULT_WORK,
    RELEASE,
    archive_command,
    check_inputs,
    check_rebuilt,
    isolated,
    prepare,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--tables-only",
        action="store_true",
        help="Build paper statistics from published CSVs",
    )
    modes.add_argument(
        "--verify-schedules",
        action="store_true",
        help="Also replay the recorded actions of every schedule",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK,
        help="Empty or previously restored workspace",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination for the paper tables",
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        help="Use the original evidence ZIP to rebuild reports and schedules",
    )
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 12))
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    work, output = isolated(args.work_dir), isolated(args.output)
    if work.is_relative_to(output) or output.is_relative_to(work):
        parser.error("--work-dir and --output must be separate")
    archive = (args.evidence or RELEASE / ARCHIVE).resolve()
    if (args.verify_schedules or args.evidence is not None) and not archive.is_file():
        parser.error(
            f"Missing evidence ZIP at {archive}. Specify it with --evidence PATH."
        )
    if not args.tables_only and archive.is_file():
        checks = check_inputs(evidence=archive)
        work.mkdir(parents=True, exist_ok=True)
        with FileLock(str(work / ".reproduce.lock"), timeout=2):
            print("Restoring the authenticated formal evidence to", work, flush=True)
            snapshot = prepare(work, archive, checks[ARCHIVE])
            if args.verify_schedules:
                archive_command(
                    snapshot,
                    work,
                    ["--phase", "verify", "--workers", str(args.workers)],
                )
            archive_command(snapshot, work, ["--phase", "report"])
            audit = check_rebuilt(work, schedules=args.verify_schedules)
            from reproducibility.paper import build_tables, mechanism

            build_tables(RELEASE, output)
            mechanism(work, output)
            if args.verify_schedules:
                from reproducibility.compatibility import check_current_code

                audit["current_code"] = check_current_code(work)
            filename = (
                "schedule-replay-audit.json"
                if args.verify_schedules
                else "report-rebuild-audit.json"
            )
            write_json(output / filename, audit)
            print("Rebuilt original reports:", work / "published", flush=True)
    else:
        from reproducibility.paper import TABLE_INPUTS, build_tables

        if not args.tables_only:
            print(
                "Building tables from the GitHub paper release. "
                "For full replay, pass --evidence PATH."
            )
        check_inputs(TABLE_INPUTS)
        build_tables(RELEASE, output)
    print("Paper tables:", output, flush=True)


if __name__ == "__main__":
    main()
