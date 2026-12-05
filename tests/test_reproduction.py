"""Regression checks for paired admissions and reproduction of a sealed study."""

import json
import shutil
from itertools import combinations
from zipfile import ZipFile

import pytest

from agent.formal.confirmation import confirm_variants, nominate, promote
from agent.formal.evidence import file_hash
from agent.formal.protocol import PRIMARY
from agent.formal.statistics import all_pairs, stats
from reproducibility import release
from reproducibility.formal_v4_paper import PAPER_METHOD
from reproducibility.release import RELEASE, isolated, prepare


def test_shared_file_fingerprint_accepts_serialized_case_paths(tmp_path):
    path = tmp_path / "case.csv"
    path.write_bytes(b"orders")
    assert file_hash(str(path)) == file_hash(path)


def test_github_release_can_verify_weights_inside_external_evidence(
    tmp_path, monkeypatch
):
    checkout = tmp_path / "formal"
    shutil.copytree(
        RELEASE, checkout, ignore=shutil.ignore_patterns(release.ARCHIVE, "*.pt")
    )
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"test checkpoint")
    archive = tmp_path / "evidence.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.write(weights, release.GRAPH_CHECKPOINT.removeprefix("deployment/"))
    checks = json.loads(release.MANIFEST.read_text(encoding="utf-8"))
    checks[release.ARCHIVE] = file_hash(archive)
    checks[release.GRAPH_CHECKPOINT] = file_hash(weights)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(checks), encoding="utf-8")
    monkeypatch.setattr(release, "RELEASE", checkout)
    monkeypatch.setattr(release, "MANIFEST", manifest)

    assert release.check_inputs(evidence=archive) == checks
    local_weights = checkout / release.GRAPH_CHECKPOINT
    local_weights.parent.mkdir(parents=True, exist_ok=True)
    local_weights.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="epoch-030.pt"):
        release.check_inputs(evidence=archive)


def test_pooled_screen_preserves_candidate_without_attributing_gain_to_guard():
    def outcome(z, case):
        return [{"z": z, "case": case, "trace": str(z)}]

    panels = {
        case: {k: outcome(v, case) for k, v in [("i", 10), ("u", z), ("h", z)]}
        for case, z in [("a", 8), ("b", 11)]
    }
    edit = {"versions": {"u": "u", "h": "h"}}
    scores, eligible, _, controls, failures = confirm_variants(
        panels, [edit], ["i"], "i", "pooled"
    )
    assert scores["u"]["versus_incumbent"]["pooled_delta_minutes"] == -0.5
    assert scores["h"]["versus_incumbent"]["passes"]
    assert not scores["h"]["versus_u"]["passes"]
    assert eligible == ["u"] and not failures
    lineup, nominated = nominate(eligible, controls, "i")
    assert lineup == ["i", "u"]
    promo = promote(
        {"i": outcome(10, "new"), "u": outcome(12, "new")}, nominated, "i", controls
    )
    assert not promo["changed"] and promo["winner"] == "i"


def test_retrospective_family_preserves_pairing_and_registered_reference():
    """Selection of the paper anchor must not change the original family of tests."""
    assert PAPER_METHOD == "fixed-pooled" and PRIMARY == "always"
    methods = [PAPER_METHOD, PRIMARY, "rule", "tied"]
    rows = [
        {
            "method": m,
            "case": f"{c:02}",
            "cell": f"cell-{c // 2}",
            "size": "S",
            "mean_tardiness": b + c,
            "p95_ms": 1.0,
            "decision_ms": 2.0,
        }
        for m, b in zip(methods, (0, 1, 4, 0))
        for c in range(12)
    ]
    pairs = all_pairs(rows, first=PAPER_METHOD)
    assert {frozenset((p["method_a"], p["method_b"])) for p in pairs} == {
        frozenset(k) for k in combinations(methods, 2)
    }
    assert all(p["holm_family_size"] == len(pairs) == 6 for p in pairs)
    tied = next(
        p for p in pairs if p["method_a"] == PAPER_METHOD and p["method_b"] == "tied"
    )
    assert tied["ties"] == 12 and tied["holm_p"] == 1
    orig = {r["method"]: r for r in stats(rows)}
    proposed = next(
        p for p in pairs if p["method_a"] == PAPER_METHOD and p["method_b"] == PRIMARY
    )
    assert (
        proposed["mean_a_minus_b_minutes"]
        == -orig[PAPER_METHOD]["primary_minus_method"]
    )
    assert proposed["ci95_low"] == -orig[PAPER_METHOD]["ci95_high"]
    running = 0
    for remaining, p in zip(
        range(len(pairs), 0, -1), sorted(pairs, key=lambda x: x["paired_p"])
    ):
        running = max(running, min(1, p["paired_p"] * remaining))
        assert p["holm_p"] == running
    with pytest.raises(ValueError):
        all_pairs(rows[:-1], first=PAPER_METHOD)


def test_promotion_uses_the_matched_unconditional_control():
    lineup, nominations = nominate(["h", "u"], {"h": "u"}, "i")
    assert lineup == ["i", "h", "u"]
    panel = {
        key: [{"case": case, "z": score, "trace": key} for case in ("new-1", "new-2")]
        for key, score in {"i": 10, "h": 7, "u": 6}.items()
    }
    outcome = promote(panel, nominations, "i", {"h": "u"})
    assert outcome["scores"]["h"]["versus_incumbent"]["delta_minutes"] < 0
    assert not outcome["scores"]["h"]["passes"]
    assert outcome["winner"] == "u"


def test_reproduction_rejects_official_output_and_unrelated_directory(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        isolated(RELEASE / "blind")
    marker = tmp_path / "existing.txt"
    marker.write_text("keep")
    with pytest.raises(ValueError, match="empty"):
        prepare(tmp_path, tmp_path / "unused.zip", "x")
    assert marker.read_text() == "keep"
    (tmp_path / ".reproduction-source.json").write_text(
        json.dumps({"release_sha256": "other"})
    )
    with pytest.raises(ValueError, match="different"):
        prepare(tmp_path, tmp_path / "unused.zip", "x")
