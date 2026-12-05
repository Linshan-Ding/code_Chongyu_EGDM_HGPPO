"""The paper can change its primary without changing either registered experiment."""

import json
import socket

import pytest

from agent.formal.pce_assessment import read_csv
from agent.formal.protocol import PCE_CONTRASTS
from agent.paper.storage import json_digest
from reproducibility import formal_v4_paper, paper
from reproducibility.release import DEFAULT_OUTPUT, isolated


def test_current_paper_rebuilds_from_public_evidence_offline(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("The public paper rebuild attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", offline)
    output = paper.rebuild(tmp_path / "paper")
    expected = {p.name: p.read_bytes() for p in paper.OUTPUT.iterdir() if p.is_file()}
    assert {p.name: p.read_bytes() for p in output.iterdir()} == expected

    identity = json.loads((output / "paper-method.json").read_bytes())
    assert identity["paper_primary"] == paper.PAPER_METHOD == "pce-incumbent-only"
    assert identity["formal_v4_registered_primary"] == "always"
    assert (
        identity["supplemental_registered_primary"]
        == formal_v4_paper.PAPER_METHOD
        == "fixed-pooled"
    )
    assert identity["selection"] == "post_hoc_after_supplemental_results"
    assert identity["panels"] == {
        "blind": {"cases": 288, "seed_rows": 2592, "deployment_rows": 3168},
        "transfer": {"cases": 48, "seed_rows": 432, "deployment_rows": 528},
    }
    for table, expected_ranks, expected_means in (
        ("seed-summary", [1, 2], [227.0377, 196.8050]),
        ("deployment-ranking", [1, 3], [225.7514, 195.9653]),
    ):
        rows = [
            r for r in read_csv(output / f"{table}.csv") if r["paper_primary"] == "True"
        ]
        assert [r["panel"] for r in rows] == ["blind", "transfer"]
        assert [int(r["rank"]) for r in rows] == expected_ranks
        assert [float(r["mean_tardiness"]) for r in rows] == pytest.approx(
            expected_means, abs=0.00005
        )
        if table == "deployment-ranking":
            assert [int(r["case_best"]) for r in rows] == [79, 13]
    contrasts = read_csv(output / "paired-contrasts.csv")
    assert [(r["method_a"], r["method_b"]) for r in contrasts] == list(PCE_CONTRASTS)
    assert [r["holm_family_size"] for r in contrasts] == ["2", "2"]
    deploy = json.loads((output / "deployment.json").read_bytes())
    mechanism = json.loads((output / "mechanism.json").read_bytes())
    assert (
        json_digest(deploy["descriptor"]) == identity["solver"] == mechanism["solver"]
    )
    assert (
        mechanism["rounds"],
        mechanism["confirmed_h"],
        mechanism["better_than_incumbent"],
        mechanism["better_than_both"],
        mechanism["incumbent_only_round_winners"],
    ) == (90, 77, 31, 4, 8)
    (origin,) = mechanism["deployment_origins"]
    assert (origin["design_seed"], origin["generation"], origin["h"]) == (
        101,
        14,
        deploy["solver"],
    )
    assert origin["pooled_h_minus_i_minutes"] < 0 < origin["pooled_h_minus_u_minutes"]
    assert origin["matched_u"] == origin["promotion_winner"]
    assert (
        origin["retained_in_pool"]
        and origin["selection_h_minutes"] < origin["selection_u_minutes"]
    )


def test_historical_and_current_rebuilds_protect_each_others_results():
    with pytest.raises(ValueError, match="separate"):
        isolated(paper.OUTPUT)
    with pytest.raises(ValueError, match="separate"):
        isolated(DEFAULT_OUTPUT, manuscript=True)
    for manuscript in (False, True):
        with pytest.raises(ValueError, match="separate"):
            isolated(paper.SOURCE / "blind", manuscript=manuscript)
    assert isolated(paper.OUTPUT, manuscript=True) == paper.OUTPUT
    assert isolated(DEFAULT_OUTPUT) == DEFAULT_OUTPUT


def test_published_case_replays_from_an_empty_directory(tmp_path):
    result = paper.replay_case("ft-blind-000-S-D1-65-50", tmp_path)
    frozen = json.loads((tmp_path / "freeze.json").read_bytes())
    assert result["solver"] == frozen["methods"][paper.PAPER_METHOD]
    assert result["mean_tardiness"] == pytest.approx(result["published_mean_tardiness"])
    assert (tmp_path / "instances" / f"{result['case']}.csv").is_file()
