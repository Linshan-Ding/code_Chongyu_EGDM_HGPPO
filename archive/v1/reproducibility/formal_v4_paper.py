"""Reproduce the first, fixed-pooled manuscript from the original formal-v4 release."""

import csv
from collections import Counter
from math import isfinite
from pathlib import Path

from agent.formal.protocol import EPS, GENERATIVE, METHODS
from agent.formal.protocol import PRIMARY as REGISTERED_PRIMARY
from agent.formal.statistics import all_pairs, stats
from agent.formal.tables import csv_file
from agent.paper.storage import json_digest, read_json, write_json

# A presentation decision made after the original blind evaluation.
PAPER_METHOD = "fixed-pooled"
PANELS = {
    "blind": {"S": (35, 96), "M": (80, 96), "L": (160, 96)},
    "transfer": {"M": (50, 24), "L": (100, 24)},
}
TABLE_INPUTS = [
    "freeze.json",
    *(
        f"{split}/{name}"
        for split in PANELS
        for name in ("per-case.csv", "design-seeds.csv", "summary.json")
    ),
]


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _case_records(folder, sizes):
    records = _read_csv(folder / "per-case.csv")
    cases = {}
    for row in records:
        for field in ("mean_tardiness", "decision_ms", "p95_ms"):
            row[field] = float(row[field])
            if not isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"Invalid {field} for {row['case']}")
        group = (row["size"], row["cell"])
        if cases.setdefault(row["case"], group) != group:
            raise ValueError("A paired case changed its physical setting")
        seeds = int(row["online_runs"])
        if seeds != (3 if row["method"] == "RH-ALNS" else 1):
            raise ValueError("Unexpected online seed count")
    if Counter(size for size, _ in cases.values()) != {
        s: n for s, (_, n) in sizes.items()
    } or {r["method"] for r in records} != set(METHODS):
        raise ValueError("Incomplete registered panel")
    return records


def _ranking(rows):
    return [
        dict(
            rank=i,
            method=r["method"],
            paper_primary=r["method"] == PAPER_METHOD,
            registered_primary=r["method"] == REGISTERED_PRIMARY,
            cases=r["cases"],
            mean_tardiness_minutes=r["mean_tardiness"],
            case_best=r["case_best"],
            mean_case_p95_ms=r["mean_case_p95_ms"],
            mean_decision_ms_per_case=r["mean_decision_ms_per_case"],
        )
        for i, r in enumerate(rows, start=1)
    ]


def build_tables(release, output):
    frozen = read_json(release / "freeze.json")
    if frozen["primary"] != REGISTERED_PRIMARY or set(frozen["methods"]) != set(
        METHODS
    ):
        raise ValueError("Published deployment roster differs from the registration")
    tables, size_rows, seed_rows = {}, [], []
    for split, sizes in PANELS.items():
        folder = release / split
        records = _case_records(folder, sizes)
        original = read_json(folder / "summary.json")
        full = stats(records)
        if full != original["methods"]:
            raise ValueError(
                f"Recalculated {split} statistics differ from the original"
            )
        ranking = _ranking(full)
        if split == "blind":
            pairs = all_pairs(records, first=PAPER_METHOD)
            against = {r["method_b"]: r for r in pairs if r["method_a"] == PAPER_METHOD}
            for row in ranking:
                comparison = against.get(row["method"], {})
                row.update(
                    fixed_pooled_minus_method_minutes=comparison.get(
                        "mean_a_minus_b_minutes", 0.0
                    ),
                    paired_ci95_low_minutes=comparison.get("ci95_low"),
                    paired_ci95_high_minutes=comparison.get("ci95_high"),
                    posthoc_holm_p_all_55=comparison.get("holm_p"),
                )
            tables["blind-pairwise.csv"] = pairs
        tables["main.csv" if split == "blind" else "transfer.csv"] = ranking
        for size, (orders, _) in sizes.items():
            result = stats([r for r in records if r["size"] == size])
            if result != original["by_size"][size]:
                raise ValueError(f"Recalculated statistics differ for {split}/{size}")
            size_rows.extend(
                dict(panel=split, size=size, orders=orders, **r)
                for r in _ranking(result)
            )
        for r in _read_csv(folder / "design-seeds.csv"):
            key = f"{r['method']}/{r['design_seed']}"
            if float(r["mean_tardiness"]) != original["seed_scores"][key]:
                raise ValueError(f"Design-seed score differs for {key}")
            seed_rows.append(
                dict(
                    panel=split,
                    **r,
                    matches_deployment=frozen["runs"][key]
                    == frozen["methods"][r["method"]],
                )
            )
    if len(seed_rows) != len(PANELS) * (len(GENERATIVE) + 1) * 3:
        raise ValueError("Incomplete design-seed results")
    tables.update({"by-size.csv": size_rows, "design-seeds.csv": seed_rows})
    for name, records in tables.items():
        csv_file(output / name, records)


def mechanism(work, output):
    """Trace each evaluated conditional program to its matched unconditional version."""
    reg = read_json(work / "registry.json")
    frozen = read_json(work / "freeze.json")["methods"][PAPER_METHOD]
    candidates, rounds, origins = [], [], []
    for seed in reg["seeds"]:
        previous_hash = None
        for generation in range(1, reg["rounds"] + 1):
            path = Path(
                "variants",
                PAPER_METHOD,
                f"seed-{seed}",
                f"r{generation:02d}",
                "round.json",
            )
            record = read_json(work / path)
            digest = record.pop("record_hash")
            if (
                json_digest(record) != digest
                or record["previous_record_hash"] != previous_hash
                or (record["method"], record["seed"], record["generation"])
                != (PAPER_METHOD, seed, generation)
            ):
                raise ValueError(f"Invalid design lineage: {path}")
            previous_hash = digest
            confirm, promo = record["confirmation"], record["promotion"]
            if confirm["rule"] != "pooled":
                raise ValueError("Unexpected confirmation rule")
            counts = Counter()
            for h, u in confirm["guard_controls"].items():
                scores = confirm["scores"][h]
                inc, control = scores["versus_incumbent"], scores["versus_u"]
                wins_inc = inc["pooled_delta_minutes"] < -EPS
                wins_u = control["pooled_delta_minutes"] < -EPS
                if (wins_inc, wins_u) != (inc["passes"], control["passes"]):
                    raise ValueError(f"Invalid recorded comparison: {path}")
                counts["evaluated"] += 1
                counts["beats_incumbent"] += wins_inc
                counts["beats_both"] += wins_inc and wins_u
                counts["beats_incumbent_only"] += wins_inc and not wins_u
                candidates.append(
                    dict(
                        design_seed=seed,
                        generation=generation,
                        conditional=h,
                        unconditional=u,
                        incumbent=promo["previous_incumbent"],
                        h_minus_incumbent_minutes=inc["pooled_delta_minutes"],
                        h_minus_u_minutes=control["pooled_delta_minutes"],
                        beats_incumbent=wins_inc,
                        beats_both=wins_inc and wins_u,
                        round_record=path.as_posix(),
                        record_hash=digest,
                    )
                )
            rounds.append(
                dict(
                    design_seed=seed,
                    generation=generation,
                    **{
                        name: counts[name]
                        for name in (
                            "evaluated",
                            "beats_incumbent",
                            "beats_both",
                            "beats_incumbent_only",
                        )
                    },
                    round_record=path.as_posix(),
                    record_hash=digest,
                )
            )
            member = record["population"].get(frozen)
            if member and member["generation"] == generation:
                origins.append(
                    dict(
                        seed=seed,
                        generation=generation,
                        operator=member["operator"],
                        version=member["version"],
                        round_record=path.as_posix(),
                        record_hash=digest,
                    )
                )
    totals = {
        k: sum(r[k] for r in rounds)
        for k in ("evaluated", "beats_incumbent", "beats_both", "beats_incumbent_only")
    }
    csv_file(output / "mechanism-candidates.csv", candidates)
    csv_file(output / "mechanism-by-round.csv", rounds)
    write_json(
        output / "mechanism-summary.json",
        dict(
            method=PAPER_METHOD,
            analysis="post_hoc",
            rounds=len(rounds),
            **totals,
            frozen_program=frozen,
            origins=origins,
        ),
    )
