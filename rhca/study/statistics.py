"""Statistics of the study.

The unit of analysis is the design run. The outcome of a run on a panel is
the mean tardiness in minutes of its final program over the cases of the
panel, every case counting once. A lower value is better.

Run-level outcomes of two methods are compared with the two-sided
Mann-Whitney test and the Vargha-Delaney effect size. A deterministic rule
has a single outcome; the runs of a method are compared with it by the exact
sign test. The uncertainty of a mean difference comes from a two-level
bootstrap over runs and cases. The p-values of the primary family are
adjusted by Holm's procedure.
"""

import math

import numpy as np
from scipy import stats as scipy_stats

EXACT_LIMIT = 60  # pooled runs up to which the rank-sum distribution is enumerated


def a12(a, b):
    """Vargha-Delaney effect size for minimisation: P(A < B) + 0.5 P(A = B).

    The value is 0.5 when the methods are exchangeable and 1 when every run of
    A is better (lower) than every run of B.
    """
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    less = np.count_nonzero(a[:, None] < b[None, :])
    equal = np.count_nonzero(a[:, None] == b[None, :])
    return float((less + 0.5 * equal) / (a.size * b.size))


def rank_sum_p(a, b):
    """Two-sided p-value of the Mann-Whitney (Wilcoxon rank-sum) test.

    The null distribution is that of the rank sum of the first sample over all
    assignments of the pooled observations to the two samples, with midranks
    for ties. It is obtained by dynamic programming, so the p-value is exact
    for every pattern of ties (several runs may return the same program).
    Beyond ``EXACT_LIMIT`` pooled observations the normal approximation with
    tie correction is used.
    """
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.size == 0 or b.size == 0:
        raise ValueError("both samples need at least one run")
    pooled = np.concatenate([a, b])
    if pooled.size > EXACT_LIMIT:
        return float(scipy_stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic").pvalue)
    ranks = np.rint(2 * scipy_stats.rankdata(pooled)).astype(int).tolist()  # doubled midranks
    n, total = a.size, pooled.size
    ways = [dict() for _ in range(n + 1)]  # ways[k][s]: subsets of size k with rank sum s
    ways[0][0] = 1
    for rank in ranks:
        for k in range(n, 0, -1):
            target = ways[k]
            for value, count in ways[k - 1].items():
                target[value + rank] = target.get(value + rank, 0) + count
    observed = sum(ranks[:n])
    centre = n * sum(ranks)  # total * E[rank sum], in integers
    distance = abs(total * observed - centre)
    extreme = sum(count for value, count in ways[n].items() if abs(total * value - centre) >= distance)
    return extreme / math.comb(total, n)


def sign_test_p(values, constant):
    """Two-sided exact sign test of outcomes against a fixed value.

    Under the null hypothesis an outcome is as likely below the value as above
    it. Outcomes equal to the value carry no information and are left out.
    """
    values = np.asarray(values, float).ravel()
    below = int(np.count_nonzero(values < constant))
    above = int(np.count_nonzero(values > constant))
    n = below + above
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(below, above) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def holm(pvalues):
    """Holm-adjusted p-values in the order of the input."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - position) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def strata_of(cases):
    """Resampling strata of a panel.

    ``cases`` are dictionaries with size, scenario, load and relocation. A
    stratum is a configuration; when a configuration has a single case (the
    generalisation and tiny panels) the strata are size and load level.
    """
    full = [(c["size"], c["scenario"], c["load"], c["relocation"]) for c in cases]
    if min(full.count(label) for label in set(full)) >= 2:
        return full
    return [(c["size"], c["load"]) for c in cases]


def _run_means(matrix, samples, rng):
    runs = matrix.shape[0]
    if runs == 1:
        return np.broadcast_to(matrix, (samples, matrix.shape[1]))
    weights = np.zeros((samples, runs))
    draws = rng.integers(runs, size=(samples, runs - 1))
    np.add.at(weights, (np.arange(samples)[:, None], draws), 1.0 / (runs - 1))
    return weights @ matrix


def bootstrap_difference(a, b, strata, *, samples=10000, seed=0):
    """Mean difference A - B with a two-level percentile interval.

    ``a`` and ``b`` are arrays (runs x cases) on the same cases. Runs are
    resampled within each method, cases within each stratum and jointly for
    both methods, so the comparison stays paired on the cases. Each level
    draws one unit fewer than it has (the rescaling bootstrap of Rao and Wu),
    which makes the bootstrap variance of a mean equal to its unbiased
    estimate for the small numbers of runs and of cases per stratum used
    here. A method with a single row (a rule baseline) is not resampled over
    runs. Resampling both crossed factors counts their interaction more than
    once, so the interval is slightly conservative.

    Returns a dictionary with ``difference``, ``low``, ``high`` (95 %
    interval) and ``standard_error``.
    """
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    if a.shape[1] != b.shape[1] or a.shape[1] != len(strata):
        raise ValueError("both methods need results on the same cases")
    rng = np.random.default_rng(seed)
    delta = _run_means(a, samples, rng) - _run_means(b, samples, rng)
    groups = {}
    for index, label in enumerate(strata):
        groups.setdefault(label, []).append(index)
    weights = np.zeros((samples, a.shape[1]))
    rows = np.arange(samples)[:, None]
    for label in sorted(groups, key=str):
        members = np.array(groups[label])
        if members.size == 1:
            weights[:, members[0]] = 1.0
            continue
        draws = members[rng.integers(members.size, size=(samples, members.size - 1))]
        np.add.at(weights, (rows, draws), members.size / (members.size - 1))
    values = (weights * delta).sum(axis=1) / a.shape[1]
    low, high = np.percentile(values, [2.5, 97.5])
    return {"difference": float(a.mean() - b.mean()), "low": float(low), "high": float(high),
            "standard_error": float(values.std(ddof=1))}


def contrast(a, b, strata, *, samples=10000, seed=0):
    """All statistics of one comparison of method A with method B on a panel.

    The test is the rank-sum test of the run-level outcomes. When exactly one
    side has a single row (a deterministic rule) the rank-sum test cannot
    reject (10 runs against 1 give p >= 2/11), so the outcomes of the other
    side are compared with that value by the sign test.
    """
    a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    ya, yb = a.mean(axis=1), b.mean(axis=1)
    interval = bootstrap_difference(a, b, strata, samples=samples, seed=seed)
    case_a, case_b = a.mean(axis=0), b.mean(axis=0)
    if ya.size > 1 and yb.size == 1:
        test, p = "sign", sign_test_p(ya, yb[0])
    elif ya.size == 1 and yb.size > 1:
        test, p = "sign", sign_test_p(yb, ya[0])
    else:
        test, p = "rank-sum", rank_sum_p(ya, yb)
    return {
        "test": test,
        "runs_a": int(a.shape[0]),
        "runs_b": int(b.shape[0]),
        "mean_a": float(ya.mean()),
        "mean_b": float(yb.mean()),
        "difference": interval["difference"],
        "relative_difference": float(interval["difference"] / yb.mean()) if yb.mean() else None,
        "ci95_low": interval["low"],
        "ci95_high": interval["high"],
        "p_value": float(p),
        "a12": a12(ya, yb),
        "cases_better": int(np.count_nonzero(case_a < case_b - 1e-9)),
        "cases_equal": int(np.count_nonzero(np.abs(case_a - case_b) <= 1e-9)),
        "cases_worse": int(np.count_nonzero(case_a > case_b + 1e-9)),
    }


def family(primary, others, strata, *, samples=10000, seed=0):
    """Contrasts of the primary method with each other method, Holm-adjusted.

    ``others`` maps a method name to its (runs x cases) array. The seed of
    each bootstrap depends on the position in the family only.
    """
    rows = [{"method": name, **contrast(primary, matrix, strata, samples=samples, seed=seed + i)}
            for i, (name, matrix) in enumerate(others.items())]
    for row, adjusted in zip(rows, holm([row["p_value"] for row in rows]), strict=True):
        row["holm_p"] = adjusted
        row["family_size"] = len(rows)
    return rows


def summary(matrix):
    """Run-level outcomes of one method on one panel."""
    y = np.atleast_2d(np.asarray(matrix, float)).mean(axis=1)
    return {
        "runs": int(y.size),
        "mean": float(y.mean()),
        "sd": float(y.std(ddof=1)) if y.size > 1 else 0.0,
        "median": float(np.median(y)),
        "best": float(y.min()),
        "worst": float(y.max()),
    }


def friedman(table, *, alpha=0.05):
    """Friedman test of methods over blocks, with mean ranks.

    ``table`` maps a method to its values on the blocks (configurations), in
    the same order for all methods. Returns the statistic, its p-value, the
    mean rank of every method (1 is best) and the critical difference of the
    Nemenyi test at ``alpha``.
    """
    names = list(table)
    data = np.array([table[name] for name in names], float).T  # blocks x methods
    blocks, k = data.shape
    ranks = np.vstack([scipy_stats.rankdata(row) for row in data])
    out = {"blocks": int(blocks), "methods": k,
           "mean_ranks": {name: float(value) for name, value in zip(names, ranks.mean(axis=0))},
           "statistic": None, "p_value": None, "critical_difference": None}
    if k >= 3 and blocks >= 2 and np.ptp(ranks, axis=1).any():
        statistic, p = scipy_stats.friedmanchisquare(*data.T)
        q = scipy_stats.studentized_range.ppf(1 - alpha, k, np.inf) / math.sqrt(2)
        out.update(statistic=float(statistic), p_value=float(p),
                   critical_difference=float(q * math.sqrt(k * (k + 1) / (6 * blocks))))
    return out


def by_group(matrix, labels):
    """Mean over runs and cases for every group of cases, in sorted group order."""
    matrix = np.atleast_2d(np.asarray(matrix, float))
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(label, []).append(index)
    return {label: float(matrix[:, members].mean()) for label, members in sorted(groups.items(), key=str)}


def panel_size(primary, others, configurations, reference_mean, *, runs, cases_per_configuration,
               power=0.80, alpha=0.05, relative_difference=0.02):
    """Number of cases per configuration of the confirmatory panel (pilot rule).

    For every contrast of the primary method the variance of the difference of
    two method means is split into a run part and a case part:

      run part    (s_A^2 + s_B^2) / runs, with s^2 the variance of the
                  run-level outcomes of a method on the pilot panel;
      case part   w^2 / (configurations * n), with w^2 the mean
                  within-configuration variance of the case-level difference
                  of the two method means.

    Both parts are averaged over the contrasts. The minimum detectable
    difference of a two-sided test at level ``alpha`` with the given power is
    (z_{1-alpha/2} + z_{power}) times the standard error. The rule returns the
    smallest n among ``cases_per_configuration`` whose detectable difference
    does not exceed ``relative_difference`` times the mean tardiness of the
    reference rule, or the largest n when none does.
    """
    primary = np.atleast_2d(np.asarray(primary, float))
    labels = sorted(set(configurations), key=str)
    members = [[i for i, label in enumerate(configurations) if label == name] for name in labels]
    if min(len(m) for m in members) < 2:
        raise ValueError("the rule needs at least two pilot cases per configuration")
    run_parts, case_parts = [], []
    for matrix in others.values():
        matrix = np.atleast_2d(np.asarray(matrix, float))
        if min(primary.shape[0], matrix.shape[0]) < 2:
            raise ValueError("the rule needs at least two pilot runs per method")
        run_parts.append(primary.mean(axis=1).var(ddof=1) + matrix.mean(axis=1).var(ddof=1))
        d = primary.mean(axis=0) - matrix.mean(axis=0)
        case_parts.append(float(np.mean([d[m].var(ddof=1) for m in members])))
    run_part, case_part = float(np.mean(run_parts)) / runs, float(np.mean(case_parts)) / len(labels)
    factor = float(scipy_stats.norm.ppf(1 - alpha / 2) + scipy_stats.norm.ppf(power))
    target = float(relative_difference * reference_mean)
    rows = []
    for n in sorted(cases_per_configuration):
        error = math.sqrt(run_part + case_part / n)
        rows.append({"cases_per_configuration": int(n), "standard_error": error,
                     "detectable_difference": factor * error, "meets_target": bool(factor * error <= target)})
    chosen = next((row["cases_per_configuration"] for row in rows if row["meets_target"]),
                  rows[-1]["cases_per_configuration"])
    return {"chosen": chosen, "target_difference": target, "run_variance_of_difference": run_part,
            "case_variance_per_case": case_part, "candidates": rows}


def token_statistics(charges, *, factor=1.5, step=1024):
    """Output tokens per role, share of truncated answers and a suggested limit.

    ``charges`` are the charge records of sealed calls. The suggested limit is
    ``factor`` times the 95th percentile of the completion tokens, rounded up
    to a multiple of ``step``.
    """
    roles = {}
    for charge in charges:
        roles.setdefault(charge["role"], []).append(charge)
    out = {}
    for role, items in sorted(roles.items()):
        completion = np.array([c["completion_tokens"] for c in items], float)
        reasoning = np.array([c["reasoning_tokens"] for c in items], float)
        p95 = float(np.percentile(completion, 95))
        out[role] = {
            "calls": len(items),
            "completion_p50": float(np.percentile(completion, 50)),
            "completion_p95": p95,
            "completion_max": float(completion.max()),
            "reasoning_share": float(reasoning.sum() / completion.sum()) if completion.sum() else 0.0,
            "truncated_share": float(np.mean([c["finish_reason"] != "stop" for c in items])),
            "at_limit_share": float(np.mean([c["completion_tokens"] >= 0.9 * c["max_tokens"] for c in items])),
            "seconds_p50": float(np.percentile([c["seconds"] for c in items], 50)),
            "seconds_p95": float(np.percentile([c["seconds"] for c in items], 95)),
            "suggested_limit": int(math.ceil(factor * p95 / step) * step),
        }
    return out
