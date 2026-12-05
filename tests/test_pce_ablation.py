"""Offline contracts for the three-arm supplemental study; all generated outcomes are fixtures."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from agent.formal import (
    assessment,
    design_client,
    evolution,
    pce_assessment,
    pce_report,
    selection,
    study,
)
from agent.formal.confirmation import confirm_variants, nominate, promote
from agent.formal.protocol import (
    LIMIT,
    PCE_ARMS,
    PCE_CONTRASTS,
    PCE_HISTORICAL,
    PCE_PROFILE,
    PHASES,
)
from agent.formal.statistics import paired_seed_contrasts
from agent.formal.variation import collect_edits
from agent.paper.storage import json_digest, read_json, write_json
from reproducibility.pce_inputs import historical_scores, registration


@pytest.mark.parametrize("u", [7.0, 8.0, 8.0 + 1e-9])
def test_matched_contrast_at_both_gates(u):
    def outcome(phase):
        return {
            k: [dict(case=phase, z=v, trace=k)]
            for k, v in dict(i=10.0, u=u, h=8.0).items()
        }

    panels = {p: outcome(p) for p in ("a", "b")}
    edit = {"versions": {"h": "h", "u": "u"}}
    for require in (True, False):
        scores, eligible, _, controls, _ = confirm_variants(
            panels, [edit], ["i"], "i", "pooled", require_matched=require
        )
        assert ("h" in eligible) == (not require)
        assert scores["h"]["versus_u"]["pooled_delta_minutes"] == pytest.approx(8 - u)
        lineup, nominations = nominate(["h"], controls, "i")
        assert set(lineup) == {"i", "h", "u"}
        step = promote(
            outcome("fresh"), nominations, "i", controls, require_matched=require
        )
        assert step["scores"]["h"]["passes"] == (not require)
        assert step["scores"]["h"]["versus_u"]["delta_minutes"] == pytest.approx(8 - u)
        assert step["winner"] == ("i" if require else "h")
        bad = outcome("invalid")
        bad["u"][0] = dict(case="invalid", invalid="infeasible")
        assert (
            promote(bad, nominations, "i", controls, require_matched=require)["winner"]
            == "i"
        )


def test_u_only_deduplicates_on_u_before_scoring_or_repair():
    cold, member = evolution._cold()
    tasks = [dict(slot=n, parent=cold, donor=None, operator="local") for n in (0, 1)]
    items = [
        dict(slot=n, idea="fixture", changes={"margin": 0.22}, condition=c)
        for n, c in enumerate(("not_a_guard_variable", "queue - 0.5"))
    ]
    edits, candidates, errors = {}, {}, {}
    collect_edits(
        {"edits": items},
        tasks,
        {cold: member},
        "paired-program",
        edits,
        candidates,
        errors,
        "fixture",
        u_only=True,
    )
    assert len(candidates) == 1 and set(errors) == {1}
    assert edits[0]["condition_audit"] == items[0]["condition"]
    assert edits[0]["versions"] == {"u": next(iter(candidates))}
    assert "duplicates" in errors[1]
    existing = next(iter(candidates))
    edits, errors = {}, {}
    collect_edits(
        {"edits": items[:1]},
        tasks[:1],
        {cold: member, existing: {"descriptor": candidates[existing]}},
        "paired-program",
        edits,
        {},
        errors,
        "fixture",
        u_only=True,
    )
    assert errors and not edits


def fixture_registry():
    seeds = [101, 211, 307]

    def cases(panel, count):
        return [
            dict(
                instance_id=f"fixture-{panel.replace('/', '-')}-{n}",
                split=panel,
                cell=f"S-fixture-{n % 2}",
                size="S",
            )
            for n in range(count)
        ]

    panels = {
        k: cases(k, count)
        for s in seeds
        for n in (1, 2)
        for p, count in PHASES.items()
        for k in [f"{s}/r{n:02}/{p}"]
    }
    panels.update(
        {p: cases(p, 4) for p in ("selection", "diagnostic", "blind", "transfer")}
    )
    return dict(
        study="engineering-fixture-pce",
        profile=PCE_PROFILE,
        seeds=seeds,
        rounds=2,
        budgets=dict(LIMIT),
        panels=panels,
        online_seeds=[1],
        analysis="engineering fixture",
        source_registry="fixture",
        release_inputs={},
    )


def fixture_dispatch(directory, request):
    """Test double at the provider boundary. The ID labels every temporary receipt."""
    role = request["role"]
    packet = json.loads(request["messages"][1]["content"])
    answer = design_client._fixture_answer(role, packet)
    receipt = dict(
        requested_model="deepseek-flash",
        returned_model="deepseek-flash",
        reasoning_effort="high",
        thinking="enabled",
        catalog_name="DeepSeek-V4.1-Flash",
        request_id="test-only-" + request["request_hash"],
        finish_reason="stop",
        usage=dict(completion_tokens=12, prompt_tokens=30),
    )
    result = dict(
        request_hash=request["request_hash"],
        source="official-deepseek",
        answer=json.dumps(answer),
        receipt=receipt,
        attempt=1,
    )
    write_json(
        directory / "attempt-0001.json",
        dict(status="received", attempt=1, max_tokens=request["max_tokens"]),
    )
    write_json(directory / "response.json", result)
    return result


def fixture_score(desc):
    # Give every H an unbeatable score, including on selection and the fixed diagnostic set.
    if "switch" in desc["evolved"]:
        return 0.0
    return 10.0 if json_digest(desc) == evolution._cold()[0] else 5.0


def fixture_measure(root, pool, descriptions, cases, **kwargs):
    return {
        json_digest(d): [
            dict(
                solver=json_digest(d),
                case=c["instance_id"],
                z=fixture_score(d),
                p95_ms=2.0,
                decision_ms=3.0,
                trace=json_digest(d),
                identity=json_digest([c, d, "formal-unweighted-minutes-1"]),
            )
            for c in cases
        ]
        for d in descriptions
    }


def test_offline_design_freeze_evaluate_verify_report_and_resume(
    tmp_path_factory, monkeypatch
):
    from agent.paper import deepseek_api

    tmp_path = tmp_path_factory.mktemp("pce")

    def no_network(*args, **kwargs):
        pytest.fail("network access in engineering fixture")

    monkeypatch.setattr(deepseek_api, "request_json", no_network)
    monkeypatch.setattr(design_client, "_dispatch", fixture_dispatch)
    monkeypatch.setattr(study, "measure", fixture_measure)
    monkeypatch.setattr(selection, "measure", fixture_measure)
    monkeypatch.setattr(selection, "materialize", lambda *args: None)
    monkeypatch.setattr(selection, "prefix_equal", lambda *args: 1)
    monkeypatch.setattr(pce_assessment, "measure", fixture_measure)
    monkeypatch.setattr(pce_assessment, "materialize", lambda *args: None)

    def replay_fixture(task):
        root, case, desc = task
        return fixture_measure(root, None, [desc], [case])[json_digest(desc)][0]

    monkeypatch.setattr(pce_assessment, "replay", replay_fixture)
    reg = fixture_registry()
    write_json(tmp_path / "registry.json", reg)
    args = SimpleNamespace(
        method=None,
        seed=None,
        through=1,
        design_workers=2,
        offline=False,
        outer="external",
    )
    study.train_all(tmp_path, reg, None, args, controls=False)
    with pytest.raises(RuntimeError, match="Incomplete"):
        selection.freeze(tmp_path, reg, None)
    args.through = 2
    study.train_all(tmp_path, reg, None, args, controls=False)
    first_prompts = []
    for arm in PCE_ARMS:
        folder = tmp_path / "variants" / arm / "seed-101"
        request = read_json(folder / "r01/inner/02-design/request.json")
        first_prompts.append(request["messages"])
        record = evolution.replay_round(tmp_path, reg, arm, 101, 1)
        assert len(record["slots"]) == 4 and record["budget"]["calls"] == 3
        assert record["parent_selection"]["parent"] == evolution._cold()[0]
        if arm == "pce-u-only":
            assert all(set(e["versions"]) == {"u"} for e in record["edits"])
            assert all(
                "switch" not in d["evolved"] for d in record["candidates"].values()
            )
            assert set(record["discovery"]["scores"]) == set(record["candidates"])
            assert record["confirmation"]["guard_controls"] == {}
            assert "condition_audit" not in json.dumps(record["feedback"])
            next_packet = json.loads(
                read_json(folder / "r02/inner/01-diagnosis/request.json")["messages"][
                    1
                ]["content"]
            )
            assert "condition_audit" not in json.dumps(next_packet)
            assert all(
                "switch" not in t["parent"]["program"] for t in next_packet["slots"]
            )
    assert first_prompts[0] == first_prompts[1] == first_prompts[2]
    frozen = selection.freeze(tmp_path, reg, None)
    assert len(frozen["runs"]) == 9 and len(frozen["methods"]) == 3
    assert fixture_score(frozen["catalog"][frozen["methods"]["fixed-pooled"]]) == 0
    assert fixture_score(frozen["catalog"][frozen["methods"]["pce-u-only"]]) == 5
    for seed in reg["seeds"]:
        admitted = frozen["eligible"][f"pce-u-only/{seed}"]
        assert all("switch" not in frozen["catalog"][k]["evolved"] for k in admitted)
    assessment.curves(tmp_path, reg, None)
    assert pce_assessment.verify_evolution(tmp_path, reg)["replayed_rounds"] == 18
    for split in ("blind", "transfer"):
        receipt = pce_assessment.new_panel(tmp_path, reg, None, split)
        assert receipt["seed_cases"] == 36 and receipt["deployment_cases"] == 12
        assert (
            pce_assessment.new_panel(tmp_path, reg, None, split, verify=True) == receipt
        )

    def history(reg, split):
        return [
            dict(
                method=m,
                case=c["instance_id"],
                cell=c["cell"],
                size=c["size"],
                mean_tardiness=0.0,
                online_runs=1,
                p95_ms=2.0,
                decision_ms=3.0,
                source="formal-v4",
            )
            for m in PCE_HISTORICAL
            for c in reg["panels"][split]
        ]

    monkeypatch.setattr(pce_report, "historical_scores", history)
    dest = tmp_path / "paper"
    result = pce_report.publish(tmp_path, reg, dest)
    assert (
        len(result["contrasts"]) == 2
        and result["panels"]["blind"]["deployment_rows"] == 44
    )
    assert (dest / "search-curves.pdf").read_bytes().startswith(b"%PDF")
    tied = result["panels"]["blind"]["deployment_ranking"][0]
    assert tied["case_best"] == 4
    assert result == pce_report.publish(tmp_path, reg, dest)
    with (tmp_path / "results/blind/seed-cases.csv").open("a") as stream:
        stream.write("tamper\n")
    with pytest.raises(ValueError, match="disagree"):
        pce_assessment.new_panel(tmp_path, reg, None, "blind", verify=True)
    with pytest.raises(ValueError, match="changed"):
        pce_report.publish(tmp_path, reg, dest)


def test_registered_counts_and_paired_estimand():
    reg = registration()
    assert len(reg["seeds"]) * reg["rounds"] * len(PCE_ARMS) == 270
    cases = reg["panels"]["blind"]
    assert len(historical_scores(reg, "blind")) == 8 * 288
    assert len(historical_scores(reg, "transfer")) == 8 * 48
    assert [len(reg["panels"][s]) * 9 for s in ("blind", "transfer")] == [2592, 432]
    assert [len(reg["panels"][s]) * 11 for s in ("blind", "transfer")] == [3168, 528]
    for split, expected in (("blind", 3168), ("transfer", 528)):
        specs = reg["panels"][split]
        toy = [
            dict(
                method=m,
                case=c["instance_id"],
                cell=c["cell"],
                size=c["size"],
                mean_tardiness=0.0,
                online_runs=1,
                p95_ms=1.0,
                decision_ms=1.0,
            )
            for m in PCE_ARMS
            for c in specs
        ]
        combined = toy + historical_scores(reg, split)
        ranks = pce_report.deployment_ranking(combined, specs)
        assert len(combined) == expected and len(ranks) == 11
        assert all(
            r["case_best"] == len(specs) for r in ranks if r["method"] in PCE_ARMS
        )
        seed_rows = [dict(r, design_seed=s) for s in reg["seeds"] for r in toy]
        means, per_seed, per_case = pce_report.seed_tables(seed_rows, reg, split)
        assert (
            len(means) == 3 and len(per_seed) == 9 and len(per_case) == 3 * len(specs)
        )
    # Shuffled rows with large between-seed/case effects and three different paired offsets.
    cases = cases[:36]
    rows = [
        dict(
            method=m,
            design_seed=s,
            case=c["instance_id"],
            cell=c["cell"],
            size=c["size"],
            mean_tardiness=s + j * 10 + i * (2, 4, 12)[k],
        )
        for i, m in enumerate(PCE_ARMS)
        for k, s in enumerate(reg["seeds"])
        for j, c in enumerate(cases)
    ]
    stats, per_seed = paired_seed_contrasts(
        rows[::-1], PCE_ARMS, reg["seeds"], PCE_CONTRASTS
    )
    assert all(
        r["a_minus_b_minutes"] == -6
        and r["ci95_low"] == r["ci95_high"] == -6
        and r["paired_p"] <= r["holm_p"]
        and r["holm_family_size"] == 2
        for r in stats
    )
    assert [r["a_minus_b_minutes"] for r in per_seed[:3]] == [-2, -4, -12]
    with pytest.raises(ValueError, match="Incomplete"):
        paired_seed_contrasts(rows[:-1], PCE_ARMS, reg["seeds"], PCE_CONTRASTS)
    with pytest.raises(ValueError, match="Duplicate"):
        paired_seed_contrasts(
            [*rows, deepcopy(rows[0])], PCE_ARMS, reg["seeds"], PCE_CONTRASTS
        )


def test_unknown_receipts_cannot_expand_the_round_token_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(
        design_client, "_dispatch", lambda *args: pytest.fail("unexpected dispatch")
    )
    for role, attempt, maximum in (
        ("01-diagnosis", 1, 2200),
        ("02-design", 1, 7800),
        ("02-design", 2, 7800),
    ):
        write_json(
            tmp_path / "inner" / role / f"attempt-{attempt:04}.json",
            dict(attempt=attempt, status="dispatched", max_tokens=maximum),
        )
    assert (
        design_client.transport_totals(tmp_path)["unknown_output_token_upper_bound"]
        == 17800
    )
    with pytest.raises(design_client.PendingInner, match="budget exhausted"):
        design_client.request_inner(
            tmp_path,
            {"profile": PCE_PROFILE},
            "repair",
            "fixture",
            {},
            7800,
            live=False,
        )


def test_physical_simulation_cost_counts_only_cache_misses(
    tmp_path_factory, monkeypatch
):
    from agent.formal import simulation

    root = tmp_path_factory.mktemp("sim")
    case, desc = {"instance_id": "engineering-case"}, evolution._cold()[1]["descriptor"]

    def simulated(root, spec, desc, path, identity):
        row = dict(
            identity=identity, case=spec["instance_id"], solver=json_digest(desc)
        )
        simulation.packed_write(path, {"row": row})
        return row

    monkeypatch.setattr(simulation, "simulate", simulated)
    first = simulation.measure(
        root, None, [desc], [case], candidates=True, accounting=root / "round-a"
    )
    again = simulation.measure(
        root, None, [desc], [case], candidates=True, accounting=root / "round-b"
    )
    assert again == first
    receipts = [read_json(p) for p in (root / "round-a").glob("*.json")]
    assert len(receipts) == 1 and receipts[0]["status"] == "complete"
    assert not (root / "round-b").exists()
