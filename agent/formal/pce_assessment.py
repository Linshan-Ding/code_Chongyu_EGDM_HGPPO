"""Score nine seed champions and three deployments against the same frozen cases."""

import csv
import math

from agent.paper.storage import json_digest, read_json

from .protocol import PCE_ARMS, PCE_STUDY, immutable
from .simulation import descriptor_key, file_hash, materialize, measure, replay
from .tables import csv_file


def verify_evolution(root, reg):
    """Rebuild each decision from its sealed replies and cached development scores."""
    from .evolution import replay_round

    tips = {}
    for method in PCE_ARMS:
        for seed in reg["seeds"]:
            for n in range(1, reg["rounds"] + 1):
                record = replay_round(root, reg, method, seed, n)
            tips[f"{method}/{seed}"] = record["record_hash"]
    return immutable(
        root / "design-replay.json",
        dict(
            registry=json_digest(reg),
            replayed_rounds=len(tips) * reg["rounds"],
            chain_tips=tips,
        ),
    )


def check_freeze(root, reg):
    frozen = read_json(root / "freeze.json")
    expected = {f"{m}/{s}" for m in PCE_ARMS for s in reg["seeds"]}
    if (
        frozen["registry"] != json_digest(reg)
        or set(frozen["methods"]) != set(PCE_ARMS)
        or set(frozen["runs"]) != expected
    ):
        raise ValueError("A complete supplemental freeze is required")
    for key in (*frozen["methods"].values(), *frozen["runs"].values()):
        if descriptor_key(frozen["catalog"][key]) != key:
            raise ValueError("Frozen solver descriptor changed")
    return frozen


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def new_panel(root, reg, pool, split, *, verify=False):
    frozen = check_freeze(root, reg)
    codes = sorted(set(frozen["methods"].values()) | set(frozen["runs"].values()))
    descs = {k: frozen["catalog"][k] for k in codes}
    opening = dict(
        freeze=json_digest(frozen),
        solvers=codes,
        panels={s: json_digest(reg["panels"][s]) for s in ("blind", "transfer")},
    )
    if verify:
        if read_json(root / "test-opening.json") != opening:
            raise ValueError("Evaluation opening differs from the freeze")
    else:
        immutable(root / "test-opening.json", opening)
    cases = reg["panels"][split]
    folder = root / "results" / split
    if verify:
        rows = {k: [] for k in codes}
        tasks = ((root, c, d) for d in descs.values() for c in cases)
        for row in pool.map(replay, tasks) if pool else map(replay, tasks):
            rows[row["solver"]].append(row)
    else:
        materialize(root, cases)
        rows = measure(root, pool, descs.values(), cases)

    scores = {}
    for key, desc in descs.items():
        scores[key] = []
        for c, row in zip(cases, rows[key], strict=True):
            if (
                row["case"] != c["instance_id"]
                or row["solver"] != key
                or row["identity"]
                != json_digest([c, desc, "formal-unweighted-minutes-1"])
                or not all(
                    math.isfinite(row[k]) and row[k] >= 0
                    for k in ("z", "p95_ms", "decision_ms")
                )
            ):
                raise ValueError("Invalid or misaligned frozen solver score")
            scores[key].append(
                dict(
                    case=row["case"],
                    cell=c["cell"],
                    size=c["size"],
                    mean_tardiness=row["z"],
                    online_runs=1,
                    p95_ms=row["p95_ms"],
                    decision_ms=row["decision_ms"],
                )
            )
    seed_rows, deployments = [], []
    for method in PCE_ARMS:
        key = frozen["methods"][method]
        deployments.extend(
            dict(method=method, **row, source=PCE_STUDY) for row in scores[key]
        )
        for seed in reg["seeds"]:
            key = frozen["runs"][f"{method}/{seed}"]
            seed_rows.extend(
                dict(method=method, design_seed=seed, solver=key, **row)
                for row in scores[key]
            )
    tables = {"seed-cases.csv": seed_rows, "deployment-cases.csv": deployments}
    for name, values in tables.items():
        path = folder / name
        if verify:
            if read_csv(path) != [
                {k: str(v) for k, v in row.items()} for row in values
            ]:
                raise ValueError(f"Replayed schedules disagree with {split}/{name}")
        else:
            csv_file(path, values)
    receipt = dict(
        freeze=opening["freeze"],
        cases=len(cases),
        seed_cases=len(seed_rows),
        deployment_cases=len(deployments),
        witnesses=len(codes) * len(cases),
        files={name: file_hash(folder / name) for name in tables},
    )
    if verify:
        if receipt != read_json(folder / "summary.json"):
            raise ValueError("Verified panel differs from the evaluation")
        immutable(folder / "verified.json", receipt)
    else:
        immutable(folder / "summary.json", receipt)
    return receipt
