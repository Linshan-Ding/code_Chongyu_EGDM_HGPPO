"""Orchestration for one registered, resumable cold-start study."""

import argparse
import platform
import shutil
import sys
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from filelock import FileLock

from agent.paper.storage import json_digest, read_json, write_json

from .assessment import curves, panel
from .graph_learning import train as train_graph
from .protocol import (
    GENERATIVE,
    PCE_ARMS,
    PCE_PROFILE,
    PROJECT,
    immutable,
    register,
    source_hashes,
)
from .selection import freeze, tuning
from .simulation import descriptor, file_hash, measure, prefix_equal, replay


def acceptance(root, reg, pool):
    from agent.paper.evolution_policy import SEED

    results = []
    candidate = {
        "method": "Urgent-ATC",
        "parameters": {"atc_k": 2.0},
        "seed": 0,
        "unit": True,
    }
    for c in reg["panels"]["scale-check"]:
        first = measure(root, pool, [candidate], [c])[json_digest(candidate)][0]
        again = replay((root, c, candidate))
        if first != again:
            raise ValueError("Scale acceptance replay failed")
        results.append(
            dict(
                size=c["size"],
                orders=c["parameters"]["instance_parameters"]["J"],
                z=first["z"],
                trace=first["trace"],
            )
        )
    n = prefix_equal(root, descriptor(SEED), reg["panels"]["selection"][0])
    return immutable(root / "scale-check.json", dict(scales=results, prefix_events=n))


def generation(root, reg, pool, method, seed, n, args):
    from .evolution import replay_round, train_one
    from .native import codex_plan
    from .outer import round_dir

    directory = round_dir(root, method, seed, n)
    if (directory / "round.json").is_file() and args.offline:
        return replay_round(root, reg, method, seed, n)

    def evaluate(descs, cases):
        if reg["profile"] == PCE_PROFILE:
            phase = cases[0]["split"].rsplit("/", 1)[-1]
            return measure(
                root,
                pool,
                descs,
                cases,
                candidates=True,
                accounting=directory / "physical-simulations" / phase,
            )
        return measure(root, pool, descs, cases, candidates=True)

    def execute():
        out = train_one(
            root,
            reg,
            method,
            seed,
            n,
            evaluate,
            live=reg["profile"] in ("formal", PCE_PROFILE) and not args.offline,
        )
        if (
            out.get("status") == "awaiting_outer"
            and args.outer == "codex"
            and not args.offline
        ):
            codex_plan(root, method, seed, n)
            out = train_one(
                root, reg, method, seed, n, evaluate, live=reg["profile"] == "formal"
            )
        if out.get("status") != "complete":
            raise RuntimeError(
                f"{method}/{seed}/{n}: {out.get('status')}: {out.get('error', out.get('outer_request', ''))}"
            )
        return out

    if (directory / "round.json").is_file():
        return execute()
    return timed(directory / "timing", execute)


def timed(folder, fn, *args):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"attempt-{len(list(folder.glob('attempt-*.json'))) + 1:04}.json"
    start = perf_counter()
    record = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
    }
    write_json(path, record)
    try:
        value = fn(*args)
        record["status"] = "complete"
        return value
    except BaseException as exc:
        record["status"] = type(exc).__name__
        raise
    finally:
        record["elapsed_seconds"] = perf_counter() - start
        write_json(path, record)


def train_all(root, reg, pool, args, *, controls=True):
    first = perf_counter()
    tasks = {}
    problems = []
    through = min(args.through or reg["rounds"], reg["rounds"])
    methods = (
        [args.method]
        if args.method
        else (PCE_ARMS if reg["profile"] == PCE_PROFILE else GENERATIVE)
    )
    seeds = [args.seed] if args.seed is not None else reg["seeds"]
    if not set(seeds) <= set(reg["seeds"]):
        raise ValueError("Unregistered design seed")
    error_log = root / "run-errors.json"
    shared_errors = reg["profile"] == PCE_PROFILE

    def owns_my_chains(item):
        return (
            item["method"] in methods
            and item["seed"] in seeds
            and item["generation"] <= through
        )

    def publish_errors(items):
        """Merge one design shard's failures into the shared campaign log."""
        if not shared_errors:
            write_json(error_log, items)
            return
        with FileLock(str(error_log) + ".lock", timeout=120):
            current = read_json(error_log) if error_log.is_file() else []
            merged = [item for item in current if not owns_my_chains(item)] + items
            if merged:
                write_json(error_log, merged)
            else:
                error_log.unlink(missing_ok=True)

    for dirname in ("variants", "solvers", "episodes", "locks"):
        (root / dirname).mkdir(parents=True, exist_ok=True)
    for method in methods:
        for seed in seeds:
            (root / "variants" / method / f"seed-{seed}").mkdir(
                parents=True, exist_ok=True
            )
    with ThreadPoolExecutor(max_workers=args.design_workers) as agents:
        if controls:
            tasks[
                agents.submit(
                    timed, root / "graph" / "timing", train_graph, root, reg, pool
                )
            ] = ("graph", 0, 0)
            tasks[
                agents.submit(
                    timed, root / "tuning" / "timing", tuning, root, reg, pool
                )
            ] = ("tuning", 0, 0)
        for seed in seeds:
            for method in methods:
                tasks[
                    agents.submit(generation, root, reg, pool, method, seed, 1, args)
                ] = (method, seed, 1)
        while tasks:
            done, _ = wait(tasks, return_when=FIRST_COMPLETED)
            for job in done:
                method, seed, n = tasks.pop(job)
                try:
                    record = job.result()
                except Exception as exc:
                    import traceback

                    item = dict(
                        method=method,
                        seed=seed,
                        generation=n,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    problems.append(item)
                    traceback.print_exc()
                    print("RUN REQUIRES ATTENTION", item, flush=True)
                    publish_errors(problems)
                    continue
                if n:
                    print(
                        f"Finished {method}/{seed} generation {n}/{through}: {record['budget']}",
                        flush=True,
                    )
                    if n < through:
                        tasks[
                            agents.submit(
                                generation, root, reg, pool, method, seed, n + 1, args
                            )
                        ] = (method, seed, n + 1)
                else:
                    print(f"Finished {method}", flush=True)
    if problems:
        raise RuntimeError(
            f"{len(problems)} run chains need recovery; see {root / 'run-errors.json'}"
        )
    if shared_errors:
        publish_errors([])
    else:
        error_log.unlink(missing_ok=True)
    write_json(
        root / "last-training-invocation.json",
        dict(elapsed_seconds=perf_counter() - first),
    )


def sign(root, reg):
    files = source_hashes()
    if reg["profile"] == PCE_PROFILE:
        for name in ("scripts/run_pce_ablation.sh", "reproducibility/pce_inputs.py"):
            files[name] = file_hash(PROJECT / name)
    immutable(
        root / "engine.json", dict(registry=json_digest(reg), scientific_sources=files)
    )
    if not (root / "runtime.json").exists():
        import numpy
        import scipy
        import torch

        immutable(
            root / "runtime.json",
            dict(
                python=sys.version,
                platform=platform.platform(),
                cpu=platform.processor(),
                numpy=numpy.__version__,
                scipy=scipy.__version__,
                torch=torch.__version__,
            ),
        )


def run(root, profile, phase, args):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    reg = register(root, profile)
    if phase == "register":
        print(
            "Registered",
            reg["study"],
            {k: len(reg["panels"][k]) for k in ("selection", "blind", "transfer")},
            flush=True,
        )
        return
    if phase == "protocol-pdf":
        from .figures import protocol_pdf

        print(protocol_pdf(root, reg), flush=True)
        return
    if phase == "status":
        print(status(root, reg), flush=True)
        return
    if phase == "report":
        from .publication import publish

        print(publish(root, reg), flush=True)
        return
    if phase == "pack":
        from .evidence import pack

        print(pack(root), flush=True)
        return
    if phase == "scale-check" and profile == "formal":
        return run(root.parent / "smoke", "smoke", phase, args)
    if phase == "all" and profile == "formal":
        smoke = root.parent / "smoke"
        expected = json_digest(source_hashes())
        if (
            not (smoke / "acceptance.json").is_file()
            or read_json(smoke / "acceptance.json").get("sources") != expected
        ):
            run(smoke, "smoke", "all", args)
    with (
        FileLock(str(root / "campaign.lock"), timeout=2),
        ProcessPoolExecutor(max_workers=args.workers) as pool,
    ):
        sign(root, reg)
        if phase == "scale-check":
            print(acceptance(root, reg, pool), flush=True)
            return
        if phase == "graph":
            train_graph(root, reg, pool)
            return
        if phase == "tune":
            tuning(root, reg, pool)
            return
        if phase in ("all", "design"):
            if profile == "smoke" and phase == "all":
                acceptance(root, reg, pool)
            train_all(root, reg, pool, args, controls=phase == "all")
            if phase == "design":
                return
        if phase in ("all", "freeze"):
            freeze(root, reg, pool)
        if phase in ("all", "curves"):
            curves(root, reg, pool)
        if phase in ("all", "evaluate", "verify"):
            for split in ("blind", "transfer"):
                if phase != "verify":
                    panel(root, reg, pool, split)
                if phase != "evaluate":
                    v = panel(root, reg, pool, split, verify=True)
                    print(
                        f"Replayed {split}: {v['method_cases']} scores, {v['witness_count']} schedules.",
                        flush=True,
                    )
        if phase == "all":
            from .evidence import pack
            from .publication import publish

            publish(root, reg)
            if profile == "formal":
                pack(root)
            else:
                immutable(
                    root / "acceptance.json",
                    dict(
                        sources=json_digest(source_hashes()),
                        profile=profile,
                        scale_check=file_hash(root / "scale-check.json"),
                        summaries={
                            s: file_hash(root / "results" / s / "verified.json")
                            for s in ("blind", "transfer")
                        },
                    ),
                )
            print("Complete:", root, flush=True)


def status(root, reg):
    rounds = list((root / "variants").glob("*/seed-*/r*/round.json"))
    plans = list((root / "variants").glob("*/seed-*/r*/outer-request.json"))
    return dict(
        study=reg["study"],
        completed=len(rounds),
        expected=len(GENERATIVE) * len(reg["seeds"]) * reg["rounds"],
        pending_outer=[
            p.relative_to(root).as_posix()
            for p in sorted(plans)
            if not (p.parent / "outer-plan.json").exists()
        ],
        graph=(root / "graph" / "complete.json").exists(),
        rules=(root / "tuning" / "selected.json").exists(),
        frozen=(root / "freeze.json").exists(),
        verified=[
            s
            for s in ("blind", "transfer")
            if (root / "results" / s / "verified.json").is_file()
        ],
    )


def solve(args):
    from data.io import load_instance_csv

    if not args.program or not args.instance:
        raise ValueError("solve requires --program and --instance")
    source = args.program.resolve()
    deployment = read_json(source)
    if "descriptor" in deployment:
        desc = dict(deployment["descriptor"])
    elif deployment.get("format") == "generated-policy-v1" and deployment.get(
        "unit_weights"
    ):
        desc = descriptor(deployment["program"])
    else:
        raise ValueError("Unsupported deployment artifact")
    if deployment.get("solver", json_digest(desc)) != json_digest(desc):
        raise ValueError("Exported solver checksum mismatch")
    root = (args.root or PROJECT / "result" / "single-formal").resolve()
    if "checkpoint" in desc:
        name = Path(desc["checkpoint"])
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("Invalid checkpoint location")
        dst = root / name
        if not dst.exists():
            src = source.parent / name
            if file_hash(src) != desc["sha256"]:
                raise ValueError("Deployment weight checksum differs")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    csv = args.instance.resolve()
    problem = load_instance_csv(csv)
    spec = dict(
        instance_id=problem.instance_id,
        path=str(csv),
        file_sha256=file_hash(csv),
        split="single",
    )
    row = measure(root, None, [desc], [spec])[json_digest(desc)][0]
    replay((root, spec, desc))
    print(row, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--profile", choices=["formal", "smoke", PCE_PROFILE], default="formal"
    )
    p.add_argument(
        "--phase",
        choices=[
            "all",
            "register",
            "scale-check",
            "design",
            "graph",
            "tune",
            "freeze",
            "evaluate",
            "verify",
            "curves",
            "report",
            "pack",
            "restore",
            "status",
            "protocol-pdf",
            "solve",
            "preflight",
            "bundle",
        ],
        default="all",
    )
    p.add_argument("--root", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--design-workers", type=int, default=8)
    p.add_argument("--outer", choices=["codex", "external"], default="codex")
    p.add_argument(
        "--offline",
        action="store_true",
        help="Use this formal run's saved model answers only",
    )
    p.add_argument("--method", choices=tuple(dict.fromkeys((*GENERATIVE, *PCE_ARMS))))
    p.add_argument("--seed", type=int)
    p.add_argument("--through", type=int)
    p.add_argument("--program", type=Path)
    p.add_argument("--instance", type=Path)
    p.add_argument("--evidence", type=Path)
    a = p.parse_args(argv)
    if min(a.workers, a.design_workers) < 1 or (
        a.through is not None and a.through < 1
    ):
        p.error("Worker limits and round counts must be positive")
    if a.phase != "design" and (
        a.method or a.seed is not None or a.through is not None
    ):
        p.error("Partial runs require --phase design")
    if a.profile == PCE_PROFILE:
        from .pce_study import PHASE_NAMES, run_supplement

        if a.phase not in PHASE_NAMES or (a.method and a.method not in PCE_ARMS):
            p.error("Unsupported PCE ablation phase or design method")
        if a.seed not in (None, 101, 211, 307) or (a.through and a.through > 30):
            p.error("PCE design uses seeds 101, 211, 307 and rounds 1 through 30")
        return run_supplement(a)
    if a.phase in ("preflight", "bundle") or (a.method and a.method not in GENERATIVE):
        p.error("This method or phase requires --profile pce-ablation")
    root = (a.root or PROJECT / "result" / "formal-v4" / a.profile).resolve()
    if (PROJECT / "outputs/formal-v4/formal/交付复现核验.json").is_file():
        from reproducibility.legacy import handle

        if handle(a, root):
            return
    if a.phase == "solve":
        solve(a)
    elif a.phase == "restore":
        from .evidence import restore

        if a.evidence is None:
            p.error("restore requires --evidence")
        restore(root, a.evidence)
    else:
        run(root, a.profile, a.phase, a)
