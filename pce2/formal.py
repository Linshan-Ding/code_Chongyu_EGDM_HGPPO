"""Formal I/O adapter for colliding case names under independent seed namespaces.

Mirrors the locked entry points. The only differences in the two functions
are the witness root paths. See tests/test_pce2_storage.py for a structural
check against both locked functions.
"""

import argparse
from pathlib import Path

from filelock import FileLock

from pce2.engine import Ledger, assess, require
from pce2.panels import REPS, SHARDS, inputs, run_table
from pce2.search import Context, fit
from pce2.study import check, client, extras, gate, policies, settings, validate
from rhca.llm import ReplayClient
from rhca.study import benchmark, verify
from rhca.util import immutable, json_digest, read_json


def reference_score(home, phase, shard, workers):
    if phase == "formal":
        from pce2.study import gate

        if not gate(home)["passed"]:
            raise ValueError("Blind panel blocked")
    _, rows, specs = inputs(home, phase)
    paths = home / "controls" / phase
    scoring = rows[shard::SHARDS]
    root = home / "formal-references"
    data = run_table(root, phase, specs, scoring, workers)
    immutable(paths / f"{shard}.json", data)
    jobs, checks = [], []
    for info, row in zip(data["runs"], scoring, strict=True):
        block = data["solvers"][info["solver"]]
        if block["failed"]:
            raise ValueError("Reference assessment failed")
        desc = {"program": row["program"]}
        jobs.extend(
            (str(root), s, desc, z) for s, z in zip(specs, block["z"], strict=True)
        )
        checks.extend((desc, specs[i]) for i in (0, 2 * len(specs) // 4, -1))
    print("scored", phase, shard, len(jobs), flush=True)
    for f, tasks in ((verify._replay_episode, jobs), (verify._causal, checks)):
        issues = [v for v in verify._map(f, tasks, workers) if v]
        if issues:
            raise RuntimeError(str(issues[:2]))
    immutable(
        paths / f"{shard}-verified.json",
        {
            "sha256": json_digest(data),
            "schedules": len(jobs),
            "prefixes": len(checks),
            "errors": 0,
        },
    )
    print("verified", phase, shard, len(jobs), flush=True)


def design(home, phase, idx, workers):
    plan, _, specs, stamp = check(home, phase)
    if phase == "formal":
        require(gate(home)["passed"], "Pilot did not pass")
    require(idx in range(REPS[phase]), "Unregistered index")
    folder = home / phase / f"run-{idx:02d}"
    folder.mkdir(exist_ok=True, parents=True)
    service = read_json(home / "catalog.json")
    require(
        service["model"]["id"] == "deepseek-flash"
        and service["effort"] == "high"
        and service["thinking"] == "enabled",
        "Unavailable provider",
    )
    live = client(plan, phase)

    def execute(model):
        ev = Ledger(home / "design", plan["budget"]["simulated_orders"], stamp, workers)
        try:
            cases = {
                name: benchmark.panel(name) for name in ("development", "validation")
            }
            context = Context(
                folder,
                model,
                ev,
                cases,
                plan["budget"],
                plan["designs"][phase][idx],
                settings(stamp, phase, idx),
            )
            return fit(context)
        finally:
            ev.close()

    with FileLock(str(folder / ".owner.lock"), timeout=10):
        if not (folder / "result.json").exists():
            execute(live)
        r = read_json(folder / "result.json")
        print("sealed design replay", phase, idx, flush=True)
        require(execute(ReplayClient(live.identity())) == r, "Different replay result")
        immutable(folder / "verified.json", validate(folder, plan, phase, idx, stamp))
        for panel, cases in ({phase: specs} | extras(phase)).items():
            print("scoring", phase, idx, panel, flush=True)
            assess(
                home / "formal-sim" / panel,
                folder,
                phase,
                panel,
                cases,
                policies(r, panel, phase),
                workers,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--base", type=Path, required=True)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--index", type=int, choices=range(REPS["formal"]))
    group.add_argument("--shard", type=int, choices=range(SHARDS))
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    if args.index is not None:
        design(args.base, "formal", args.index, args.workers)
    else:
        reference_score(args.base, "formal", args.shard, args.workers)
