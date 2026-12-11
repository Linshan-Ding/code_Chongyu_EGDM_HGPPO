"""Statistics of the study: exact rank-sum test, effect size, Holm, bootstrap and the pilot rule."""

from itertools import combinations

import numpy as np
import pytest
from scipy import stats

from rhca.study import statistics as st


def test_rank_sum_p_equals_the_exact_test_without_ties():
    rng = np.random.default_rng(1)
    for n, m in ((3, 3), (5, 7), (10, 10), (4, 10)):
        for _ in range(10):
            a, b = rng.normal(size=n), rng.normal(0.8, 1.0, size=m)
            reference = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue
            assert st.rank_sum_p(a, b) == pytest.approx(reference, abs=1e-12)


def test_rank_sum_p_is_exact_with_ties():
    a, b = [1.0, 2.0, 2.0, 3.0], [2.0, 3.0, 3.0, 5.0, 5.0]
    ranks = stats.rankdata(a + b)
    centre, observed = 4 * ranks.mean(), ranks[:4].sum()
    extreme = [abs(ranks[list(c)].sum() - centre) >= abs(observed - centre) - 1e-12
               for c in combinations(range(9), 4)]
    assert st.rank_sum_p(a, b) == pytest.approx(np.mean(extreme))
    # Identical outcomes (all runs return the same program) carry no evidence.
    assert st.rank_sum_p([4.0, 4.0, 4.0], [4.0, 4.0, 4.0]) == 1.0
    assert st.rank_sum_p(a, b) == pytest.approx(st.rank_sum_p(b, a))


def test_a12_is_the_probability_of_a_better_run():
    assert st.a12([1.0, 2.0], [3.0, 4.0]) == 1.0
    assert st.a12([3.0, 4.0], [1.0, 2.0]) == 0.0
    assert st.a12([1.0, 1.0], [1.0, 1.0]) == 0.5
    assert st.a12([1.0, 3.0], [2.0, 2.0]) == 0.5
    assert st.a12([1.0, 2.0, 3.0], [2.0]) == pytest.approx((1 + 0.5) / 3)


def test_sign_test_compares_runs_with_a_single_value():
    assert st.sign_test_p([1.0] * 10, 2.0) == pytest.approx(2 / 1024)
    assert st.sign_test_p([3.0] * 10, 2.0) == pytest.approx(2 / 1024)
    assert st.sign_test_p([1.0, 1.0, 1.0, 3.0], 2.0) == pytest.approx(2 * 5 / 16)
    assert st.sign_test_p([1.0, 3.0], 2.0) == 1.0
    # Outcomes equal to the value are left out.
    assert st.sign_test_p([2.0, 2.0, 1.0, 1.0, 1.0], 2.0) == pytest.approx(2 / 8)
    assert st.sign_test_p([2.0, 2.0], 2.0) == 1.0
    for values in ([1.0, 1.5, 0.2, 3.0, 0.9, 0.4, 2.5], [5.0, 1.0, 4.0, 3.0, 2.5]):
        k = sum(v < 2.0 for v in values)
        assert st.sign_test_p(values, 2.0) == pytest.approx(stats.binomtest(k, len(values), 0.5).pvalue)


def test_contrast_uses_the_sign_test_against_a_single_row():
    a, b, strata = _two_methods()
    two = st.contrast(a, b, strata, samples=200, seed=1)
    assert two["test"] == "rank-sum" and two["p_value"] == pytest.approx(st.rank_sum_p(a.mean(axis=1), b.mean(axis=1)))
    rule = a[:1] + 5.0
    one = st.contrast(a, rule, strata, samples=200, seed=1)
    assert one["test"] == "sign" and one["runs_b"] == 1
    assert one["p_value"] == pytest.approx(2 / 1024) and one["a12"] == 1.0
    mirrored = st.contrast(rule, a, strata, samples=200, seed=1)
    assert mirrored["test"] == "sign" and mirrored["p_value"] == one["p_value"] and mirrored["a12"] == 0.0
    assert st.contrast(rule, rule, strata, samples=200, seed=1)["test"] == "rank-sum"


def test_holm_adjustment():
    assert st.holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert st.holm([0.5, 0.5]) == [1.0, 1.0]
    assert st.holm([]) == []


def _two_methods(seed=5, runs=10, groups=36, per_group=3):
    rng = np.random.default_rng(seed)
    cases = groups * per_group
    case_effect = rng.normal(0, 4.0, size=(1, cases))
    a = 10 + rng.normal(0, 1.0, size=(runs, 1)) + case_effect + rng.normal(0, 0.5, size=(runs, cases))
    b = 10.5 + rng.normal(0, 1.0, size=(runs, 1)) + case_effect + rng.normal(0, 3.0, size=(1, cases)) \
        + rng.normal(0, 0.5, size=(runs, cases))
    strata = [g for g in range(groups) for _ in range(per_group)]
    return a, b, strata


def test_bootstrap_standard_error_matches_the_variance_components():
    a, b, strata = _two_methods()
    out = st.bootstrap_difference(a, b, strata, samples=20000, seed=3)
    d = a.mean(axis=0) - b.mean(axis=0)
    within = np.mean([d[i:i + 3].var(ddof=1) for i in range(0, d.size, 3)])
    expected = np.sqrt(a.mean(axis=1).var(ddof=1) / 10 + b.mean(axis=1).var(ddof=1) / 10 + within / d.size)
    assert out["standard_error"] == pytest.approx(expected, rel=0.04)
    assert out["difference"] == pytest.approx(a.mean() - b.mean())
    assert out["low"] < out["difference"] < out["high"]
    assert st.bootstrap_difference(a, b, strata, samples=500, seed=3) == st.bootstrap_difference(a, b, strata, samples=500, seed=3)


def test_bootstrap_with_a_single_row_resamples_cases_only():
    a, b, strata = _two_methods()
    rule = b[:1]
    out = st.bootstrap_difference(a, rule, strata, samples=4000, seed=1)
    d = a.mean(axis=0) - rule[0]
    within = np.mean([d[i:i + 3].var(ddof=1) for i in range(0, d.size, 3)])
    expected = np.sqrt(a.mean(axis=1).var(ddof=1) / 10 + within / d.size)
    assert out["standard_error"] == pytest.approx(expected, rel=0.08)
    with pytest.raises(ValueError):
        st.bootstrap_difference(a, b[:, :5], strata)


def test_strata_fall_back_to_size_and_load_for_single_cases():
    cases = [dict(size=s, scenario=d, load=u, relocation=r)
             for s in "SM" for d in ("D2", "D5") for u in (0.9, 1.2) for r in (0.5, 2.0)]
    assert set(st.strata_of(cases)) == {(s, u) for s in "SM" for u in (0.9, 1.2)}
    doubled = cases + cases
    assert len(set(st.strata_of(doubled))) == 16


def test_family_adjusts_only_its_members():
    a, b, strata = _two_methods()
    rows = st.family(a, {"b": b, "same": a + 0.0}, strata, samples=500, seed=2)
    assert [row["method"] for row in rows] == ["b", "same"]
    assert rows[1]["p_value"] == 1.0 and rows[1]["a12"] == 0.5 and rows[1]["cases_equal"] == len(strata)
    assert rows[0]["holm_p"] == pytest.approx(min(1.0, 2 * rows[0]["p_value"]))
    assert rows[0]["cases_better"] + rows[0]["cases_equal"] + rows[0]["cases_worse"] == len(strata)
    assert all(row["family_size"] == 2 for row in rows)


def test_summary_and_groups():
    matrix = np.array([[1.0, 3.0, 5.0, 7.0], [2.0, 4.0, 6.0, 8.0]])
    s = st.summary(matrix)
    assert s == {"runs": 2, "mean": 4.5, "sd": pytest.approx(np.std([4.0, 5.0], ddof=1)), "median": 4.5,
                 "best": 4.0, "worst": 5.0}
    assert st.summary(matrix[:1])["sd"] == 0.0
    assert st.by_group(matrix, ["S", "S", "L", "L"]) == {"L": 6.5, "S": 2.5}


def test_friedman_ranks_methods_over_blocks():
    table = {"a": [1, 2, 3, 4, 5, 6], "b": [2, 3, 4, 5, 6, 7], "c": [3, 4, 5, 6, 7, 8]}
    out = st.friedman(table)
    assert out["mean_ranks"] == {"a": 1.0, "b": 2.0, "c": 3.0}
    reference = stats.friedmanchisquare(*table.values())
    assert out["statistic"] == pytest.approx(reference.statistic) and out["p_value"] == pytest.approx(reference.pvalue)
    assert out["critical_difference"] > 0
    flat = st.friedman({"a": [1, 1], "b": [1, 1], "c": [1, 1]})
    assert flat["statistic"] is None and flat["mean_ranks"] == {"a": 2.0, "b": 2.0, "c": 2.0}
    assert st.friedman({"a": [1, 2], "b": [2, 1]})["statistic"] is None  # the test needs three methods


def test_panel_size_rule_takes_the_smallest_sufficient_panel():
    a, b, strata = _two_methods(per_group=2)
    kwargs = dict(runs=10, cases_per_configuration=[2, 3, 4])
    wide = st.panel_size(a, {"b": b}, strata, reference_mean=1000.0, **kwargs)
    assert wide["chosen"] == 2 and all(row["meets_target"] for row in wide["candidates"])
    narrow = st.panel_size(a, {"b": b}, strata, reference_mean=1.0, **kwargs)
    assert narrow["chosen"] == 4 and not any(row["meets_target"] for row in narrow["candidates"])
    errors = [row["standard_error"] for row in wide["candidates"]]
    assert errors == sorted(errors, reverse=True)
    # The detectable difference follows from the two variance parts.
    factor = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    first = wide["candidates"][0]
    expected = np.sqrt(wide["run_variance_of_difference"] + wide["case_variance_per_case"] / 2)
    assert first["detectable_difference"] == pytest.approx(factor * expected)
    middle = st.panel_size(a, {"b": b}, strata, reference_mean=wide["candidates"][1]["detectable_difference"] / 0.02 + 1e-9,
                           **kwargs)
    assert middle["chosen"] == 3
    with pytest.raises(ValueError):
        st.panel_size(a, {"b": b}, list(range(len(strata))), 10.0, **kwargs)


def test_token_statistics_suggest_a_limit():
    charges = [dict(role="design", completion_tokens=1000 * i, reasoning_tokens=600 * i, max_tokens=32768,
                    finish_reason="stop" if i < 20 else "length", seconds=float(i)) for i in range(1, 21)]
    out = st.token_statistics(charges, factor=1.5)["design"]
    assert out["calls"] == 20 and out["truncated_share"] == pytest.approx(0.05)
    assert out["completion_p95"] == pytest.approx(np.percentile([1000 * i for i in range(1, 21)], 95))
    assert out["suggested_limit"] % 1024 == 0 and out["suggested_limit"] >= 1.5 * out["completion_p95"]
    assert out["reasoning_share"] == pytest.approx(0.6)
