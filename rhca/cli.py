"""Command-line entry of the study: ``python -m rhca.cli <command>``."""

import argparse
import os
import sys


def _calibrate(args):
    from rhca.study import calibration

    record = calibration.calibrate(args.root, args.workers)
    calibration.save(record)
    chosen = record["chosen"]
    print(f"loads {chosen['loads']}, due factor {chosen['due_factor']}, "
          f"reference {calibration.rule_name(chosen['reference_rule'])}, "
          f"short orders {chosen['short_orders']}, meets targets: {record['meets_targets']}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rhca.cli", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    workers = max(1, (os.cpu_count() or 2) - 1)

    p = commands.add_parser("calibrate", help="calibrate the benchmark with rule baselines")
    p.add_argument("--root", default="runs/calibration", help="cache directory of the episodes")
    p.add_argument("--workers", type=int, default=workers)
    p.set_defaults(run=_calibrate)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
