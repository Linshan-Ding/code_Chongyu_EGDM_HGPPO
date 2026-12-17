"""All checks here must work in an independent checkout with no private runs/."""

import csv
from statistics import fmean

import pytest

from pce_current.dataset import (
    DATA,
    PUBLIC,
    catalog,
    export_csv,
    load,
    replay,
    verified_statistics,
)
from pce_current.policy import METHOD
from rhca.util import read_json


@pytest.fixture(scope="module")
def study():
    return load()


def rows(name):
    with (PUBLIC / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_all_designs_and_case_measurements_are_public(study):
    counts = catalog(study)
    assert {k: v["observations"] for k, v in counts.items()} == {
        "formal": 11520,
        "pilot": 5280,
        "holdout": 5760,
        "confirmatory": 16032,
        "generalisation": 8016,
        "tiny": 4008,
    }
    assert len(study["checkpoint_scores"]) == 505
    assert sum(map(len, study["checkpoint_scores"].values())) == 48480
    assert len(study["designs"]) == 140 and len(study["r1_designs"]) == 10
    assert sum(len(r["trajectory"]) for r in study["designs"]) == 647
    entries = study["panels"]["formal"]["runs"]
    assert [r["index"] for r in entries if r.get("source") == "supplement"] == [1, 5]


def test_rebuild_public_ranks_contrasts_and_action_counts(study):
    summary = verified_statistics(study)
    assert summary["gate"]["criteria"] == {
        "main": True,
        "generalisation": True,
    }
    for phase in ("pilot", "formal"):
        ranking = rows(phase + "-ranking.csv")
        assert len(ranking) == sum(len(s["ranking"]) for s in summary[phase].values())
        for row in ranking:
            s = summary[phase][row["panel"]]
            assert s["ranking"][int(row["rank"]) - 1] == row["method"]
            assert float(row["mean"]) == pytest.approx(
                s["scores"][row["method"]]["mean"]
            )
    tests = rows("formal-contrasts.csv")
    assert len(tests) == 12
    for test, saved in zip(summary["comparisons"], tests, strict=True):
        assert test["control"] == saved["control"]
        for field in ("difference", "ci95_low", "ci95_high", "p_value", "holm_p"):
            assert test[field] == pytest.approx(float(saved[field]))
    actions = rows("formal-actions.csv")
    assert sum(int(r["episodes"]) for r in actions) == 11520
    assert all(int(r["episodes_with_replacement"]) == 0 for r in actions)


def test_published_case_means_and_export(study, tmp_path):
    block = study["panels"]["formal"]
    for i, row in enumerate(rows("formal-cases.csv")):
        assert row["instance_id"] == block["cases"][i]["instance_id"]
        for method in catalog(study)["formal"]["methods"]:
            values = [
                block["solvers"][r["solver"]]["z"][i]
                for r in block["runs"]
                if r["method"] == method
            ]
            assert float(row[method]) == pytest.approx(fmean(values))
    dest = tmp_path / "measurements.csv"
    export_csv(study, dest)
    with dest.open(encoding="utf-8-sig", newline="") as stream:
        assert sum(1 for _ in csv.reader(stream)) == 50617
    with pytest.raises(FileExistsError):
        export_csv(study, dest)


def test_independent_replay_of_primary_baseline_and_prior_holdout(study):
    for panel, method, index in (
        ("formal", METHOD, 1),
        ("tiny", "RH-ALNS", 1),
        ("holdout", "matched-single", 0),
        ("formal", "eoh", 0),
    ):
        assert replay(study, panel, method, index, 0)["events"] > 0
    with pytest.raises(ValueError, match="Unknown method"):
        replay(study, "formal", METHOD, 10, 0)


def test_damaged_dataset_is_rejected_before_decompression(tmp_path):
    (tmp_path / "manifest.json").write_bytes((PUBLIC / "manifest.json").read_bytes())
    assert read_json(tmp_path / "manifest.json")["method"] == METHOD
    (tmp_path / DATA).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="checksum"):
        load(tmp_path)
