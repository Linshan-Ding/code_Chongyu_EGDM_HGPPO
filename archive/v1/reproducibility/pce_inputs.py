"""Recover the original ordered case lists and authenticate historical comparators."""

import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from agent.formal.evidence import file_hash
from agent.formal.protocol import (
    LIMIT,
    PCE_ARMS,
    PCE_CONTRASTS,
    PCE_HISTORICAL,
    PCE_PROFILE,
    PCE_STUDY,
    PHASES,
)
from agent.paper.storage import json_digest, read_json

from .release import MANIFEST, RELEASE, check_inputs

REGISTRY_GZ = Path(__file__).with_name("formal-v4-registry.json.gz")
REGISTRY_DIGEST = "87e191c322bae12d01177d7a5970226b02b59df82c25c598ee3bb2ff9b67db5f"
RELEASE_MANIFEST_SHA = (
    "34ca4a35ab065ddfe9e02b87573e4b7b0748e5aceae02c1b31993c6a7c0f0c48"
)
SPLITS = ("blind", "transfer")
RELEASE_FILES = ("freeze.json", *(f"{s}/per-case.csv" for s in SPLITS))


def registration():
    if file_hash(MANIFEST) != RELEASE_MANIFEST_SHA:
        raise ValueError("Formal release checksum manifest changed")
    checks = check_inputs(RELEASE_FILES)
    with gzip.open(REGISTRY_GZ, "rt", encoding="utf-8") as stream:
        source = json.load(stream)
    if (
        json_digest(source) != REGISTRY_DIGEST
        or read_json(RELEASE / "freeze.json")["registry"] != REGISTRY_DIGEST
    ):
        raise ValueError("Case registry differs from the original formal freeze")
    seeds, rounds = source["seeds"], source["rounds"]
    if (seeds, rounds, source["budgets"]) != ([101, 211, 307], 30, LIMIT):
        raise ValueError("Unexpected original experimental budget")
    counts = {
        f"{s}/r{r:02}/{phase}": n
        for s in seeds
        for r in range(1, rounds + 1)
        for phase, n in PHASES.items()
    }
    counts.update(diagnostic=36, selection=144, blind=288, transfer=48)
    panels = {name: source["panels"][name] for name in counts}
    ids = [c["instance_id"] for group in panels.values() for c in group]
    if (
        len(set(ids)) != len(ids)
        or any(len(panels[k]) != n for k, n in counts.items())
        or any(c["split"] != name for name, cases in panels.items() for c in cases)
    ):
        raise ValueError("Duplicate or misaligned original cases")
    return dict(
        study=PCE_STUDY,
        profile=PCE_PROFILE,
        objective=source["objective"],
        analysis="supplement_on_previously_unblinded_fixed_cases",
        primary=PCE_ARMS[0],
        methods=list(PCE_ARMS),
        seeds=seeds,
        rounds=rounds,
        budgets=dict(LIMIT),
        online_seeds=source["online_seeds"],
        models=dict(inner="deepseek-flash", inner_effort="high", thinking="enabled"),
        contrasts=[list(pair) for pair in PCE_CONTRASTS],
        historical_methods=list(PCE_HISTORICAL),
        source_registry=REGISTRY_DIGEST,
        release_inputs={name: checks[name] for name in RELEASE_FILES},
        panels=panels,
    )


def historical_scores(reg, split):
    """Copy only the eight prespecified deployments, in original case order."""
    path = RELEASE / split / "per-case.csv"
    if file_hash(path) != reg["release_inputs"][f"{split}/per-case.csv"]:
        raise ValueError("Historical score file differs from the registered release")
    specs = {c["instance_id"]: c for c in reg["panels"][split]}
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            method, case = item["method"], item["case"]
            if method not in PCE_HISTORICAL:
                continue
            spec = specs[case]
            if (method, case) in rows or (item["cell"], item["size"]) != (
                spec["cell"],
                spec["size"],
            ):
                raise ValueError("Historical result does not match the registered case")
            for k in ("mean_tardiness", "decision_ms", "p95_ms"):
                item[k] = float(item[k])
                if not math.isfinite(item[k]) or item[k] < 0:
                    raise ValueError("Invalid historical score")
            item["online_runs"] = int(item["online_runs"])
            if item["online_runs"] != (3 if method == "RH-ALNS" else 1):
                raise ValueError("Unexpected historical solver seed count")
            rows[method, case] = {**item, "source": "formal-v4"}
    if Counter(m for m, _ in rows) != dict.fromkeys(PCE_HISTORICAL, len(specs)):
        raise ValueError("Incomplete historical comparator panel")
    return [rows[m, c] for m in PCE_HISTORICAL for c in specs]
