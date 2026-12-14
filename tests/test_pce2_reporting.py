"""Archive and diagnostic checks on small synthetic records only."""

import gzip
import os
import tarfile
from pathlib import Path

import pytest

from pce2 import archive, diagnostics
from pce2.panels import CONTROLS, METHOD
from pce2.shocks import segments
from pce2.study import OFF, STATIC
from rhca.util import write_json


def test_cohorts_use_arrival_index():
    orders = [[i, 1, 1 + i, i] for i in range(101)]
    assert segments(list(reversed(orders)), [0.33, 0.67]) == [16, 49.5, 83.5]
    with pytest.raises(ValueError, match="order IDs"):
        segments([orders[0]] * 4, [0.33, 0.67])


def test_descriptive_best_control_fixed_per_subset():
    cases = [
        {
            "part": part,
            "scenario": scenario,
            "size": "S",
            "load": load,
            "relocation": 0.5,
        }
        for part, scenario in (
            ("main", "D4"),
            ("stress", "D4"),
            ("tight", "D3"),
            ("unseen", "D5"),
        )
        for load in (0.9, 1.2)
    ]
    groups = {m: [{"z": [10, 10] * 4}] for m in [*CONTROLS, OFF, STATIC]}
    groups[METHOD] = [{"z": [3, 4] * 4}, {"z": [5, 4] * 4}]
    groups["pce-revised"] = [{"z": [1, 11] * 4}]
    groups["eoh"] = [{"z": [12, 2] * 4}]
    groups[OFF] = [{"z": [0, 0] * 4}]
    summaries = {r["subset"]: r for r in diagnostics.subgroups(groups, cases)}
    assert summaries["d4"]["best_control"] == "pce-revised"
    assert summaries["d4"]["difference"] == -2
    assert summaries["d4"]["better"] == 2
    assert summaries["d4"]["worse"] == 2
    assert summaries["d4/load/1.2"]["best_control"] == "eoh"
    assert summaries["generalisation"]["cases"] == 4


def test_approved_archive_paths_only(tmp_path):
    if os.name == "nt" and not str(tmp_path).startswith("\\\\?\\"):
        tmp_path = Path("\\\\?\\" + str(tmp_path.resolve()))
    for name in ("plan", "gate", "lock", "complete", "cache-layout"):
        write_json(tmp_path / (name + ".json"), {"passed": True, "verified": True})
    for source in archive.CACHES:
        directory = tmp_path / source / "episodes" / ("a" * 24)
        directory.mkdir(parents=True)
        (directory / ("b" * 24 + ".json.gz")).write_bytes(gzip.compress(b"{}"))
    (tmp_path / "excluded.txt").write_text("excluded", encoding="utf-8")
    packed = archive.pack(tmp_path)
    assert archive.check(tmp_path) == packed
    assert sum(packed["counts"].values()) == len(archive.CACHES)
    with tarfile.open(tmp_path / archive.ARCHIVE, "a") as tar:
        tar.add(tmp_path / "excluded.txt", arcname="excluded.txt")
    with pytest.raises(ValueError, match="Unexpected"):
        archive.check(tmp_path)
