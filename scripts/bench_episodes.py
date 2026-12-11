"""Time online episodes of the starting program and the tuned rules.

Every solver is simulated once on registered cases of each size, in this
process and without the episode cache. The table gives the seconds per episode
and the decision time per event. The figures depend on the machine and on
what else it runs. Usage:

    python scripts/bench_episodes.py                 # one validation case per configuration
    python scripts/bench_episodes.py --panel tuning --per-configuration 1
"""

import argparse
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rhca.episode import simulate  # noqa: E402
from rhca.study import evaluation, tuning  # noqa: E402
from rhca.study.benchmark import configuration_of, panel  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", default="validation")
    parser.add_argument("--per-configuration", type=int, default=1)
    args = parser.parse_args(argv)

    seen, cases = {}, []
    for spec in panel(args.panel):
        key = configuration_of(spec)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= args.per_configuration:
            cases.append(spec)
    solvers = dict(evaluation.references())
    solvers.update({rule: descriptors[0] for rule, descriptors in tuning.solvers().items()})

    print(f"panel {args.panel}, {len(cases)} cases")
    print("| Solver | Size | Cases | Orders | Events | Seconds per episode (mean / max) | "
          "Decision ms per event | Largest P95 decision ms |")
    print("|---|---|---|---|---|---|---|---|")
    sizes = {}
    for spec in cases:
        info = evaluation.case_info(spec)
        sizes[info["size"]] = info["orders"]
    for name, desc in solvers.items():
        for size in sorted(sizes, key=sizes.get):
            seconds, rows = [], []
            for spec in cases:
                if evaluation.case_info(spec)["size"] != size:
                    continue
                started = perf_counter()
                row = simulate(spec, desc)[0]
                seconds.append(perf_counter() - started)
                rows.append(row)
            events = sum(row["events"] for row in rows)
            print(f"| {name} | {size} | {len(rows)} | {rows[0]['orders']} | {events / len(rows):.0f} | "
                  f"{sum(seconds) / len(seconds):.2f} / {max(seconds):.2f} | "
                  f"{sum(row['decision_ms'] for row in rows) / events:.2f} | "
                  f"{max(row['p95_ms'] for row in rows):.1f} |", flush=True)


if __name__ == "__main__":
    main()
