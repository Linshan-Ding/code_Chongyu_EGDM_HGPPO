"""Offline simulation runner and results verification."""

import argparse
from pathlib import Path

from pce_ablation.policy import EDITS
from pce_ablation.runner import TEST


def main():
    cli = argparse.ArgumentParser()
    tasks = cli.add_subparsers(dest="operation", required=True)
    compute = tasks.add_parser(
        "run", help="Pilot only unless design indices are supplied"
    )
    compute.add_argument("root", type=Path)
    compute.add_argument("--indices", type=int, nargs="+", choices=range(10))
    compute.add_argument("--workers", type=int, default=1)
    bundle = tasks.add_parser("assemble", help="Build the complete offline data set")
    bundle.add_argument("root", type=Path)
    tasks.add_parser(
        "verify", help="Verify raw data and reconstruct both published tables"
    )
    sample = tasks.add_parser(
        "replay", help="Recompute a single episode and compare the action trace"
    )
    sample.add_argument("arm", choices=tuple(EDITS))
    sample.add_argument("index", type=int, choices=range(10))
    sample.add_argument("panel", choices=TEST)
    sample.add_argument("case", type=int)
    dump = tasks.add_parser(
        "export", help="Write one CSV row per arm, design and test case"
    )
    dump.add_argument("path", type=Path)
    args = cli.parse_args()
    if args.operation == "run":
        from pce_ablation.runner import run

        run(args.root, args.indices, args.workers)
        return

    from pce_ablation.analysis import report
    from pce_ablation.results import assemble, export, load, replay

    if args.operation == "assemble":
        report(*assemble(args.root), write=True)
        return
    records, context = load()
    if args.operation == "replay":
        print(replay(records, context, args.index, args.arm, args.panel, args.case))
    elif args.operation == "export":
        export(records, context, args.path)
    else:
        report(records, context)


if __name__ == "__main__":
    main()
