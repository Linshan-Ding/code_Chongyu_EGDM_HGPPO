"""Time the backlog rollout against the reference implementation.

Runs episodes of a program and, at every rollout call, times the current
implementation and the reference one (tests/oracle_rollout.py) on the same
state; the two results must be equal. Usage:

    python scripts/bench_rollout.py            # recorded v1 cases S, M, L
"""

import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rhca.dsl.program as program_module  # noqa: E402
from rhca.dsl.rollout import backlog_outcomes  # noqa: E402
from rhca.episode import simulate  # noqa: E402
from tests import oracle_rollout  # noqa: E402


class Timer:
    def __init__(self):
        self.new = self.old = 0.0
        self.calls = self.layouts = 0

    def __call__(self, shop, state, layouts, atc_k, priority=None, *, prefixes=None,
                 forecast_jobs=(), due_buffer=0.0, jobs=None):
        start = perf_counter()
        result = backlog_outcomes(shop, state, layouts, atc_k, priority, prefixes=prefixes,
                                  forecast_jobs=forecast_jobs, due_buffer=due_buffer, jobs=jobs)
        middle = perf_counter()
        reference = oracle_rollout.backlog_outcomes(
            shop, state, layouts, atc_k, priority, prefixes=prefixes,
            forecast_jobs=forecast_jobs, due_buffer=due_buffer)
        end = perf_counter()
        if result != reference:
            raise AssertionError("rollout differs from the reference")
        self.new += middle - start
        self.old += end - middle
        self.calls += 1
        self.layouts += len(layouts)
        return result


def main():
    golden = json.loads((ROOT / "tests/golden/v1_golden.json").read_text(encoding="utf8"))
    specs = {i["spec"]["instance_id"]: i["spec"] for i in golden["instances"]}
    program = golden["programs"]["pce-incumbent-only/101"]["evolved"]
    cases = ["ft-blind-000-S-D1-65-50", "ft-blind-007-M-D1-95-50", "ft-blind-002-L-D1-65-50"]
    print("case, events, rollout calls, layouts, reference s, current s, ratio")
    for case in cases:
        timer = Timer()
        program_module.backlog_outcomes = timer
        row = simulate(specs[case], {"program": program})[0]
        print(f"{case}, {row['events']}, {timer.calls}, {timer.layouts}, "
              f"{timer.old:.2f}, {timer.new:.2f}, {timer.old / timer.new:.2f}")


if __name__ == "__main__":
    main()
