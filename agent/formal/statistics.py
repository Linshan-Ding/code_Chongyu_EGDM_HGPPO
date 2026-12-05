"""Case-equal tardiness and paired inference for frozen scheduling programs."""

from collections import defaultdict
from itertools import combinations
from statistics import mean

import numpy as np

from .protocol import EPS, PRIMARY


def _panel(records):
    methods = sorted({r["method"] for r in records})
    cases = sorted({r["case"] for r in records})
    if not cases or len(records) != len(cases) * len(methods):
        raise ValueError("Incomplete result rectangle")
    index = {(r["method"], r["case"]): r for r in records}
    if len(index) != len(records):
        raise ValueError("Duplicate result")
    values = {
        m: np.array([index[m, c]["mean_tardiness"] for c in cases]) for m in methods
    }
    return methods, cases, index, values


def _resampling(index, cases, reference):
    clusters = defaultdict(lambda: defaultdict(list))
    for i, case in enumerate(cases):
        item = index[reference, case]
        clusters[item["size"]][item["cell"]].append(i)
    rng = np.random.default_rng(20261126)
    draws, cell_indices = [], []
    for group in sorted(clusters.values(), key=lambda x: min(x)):
        cells = list(group.values())
        cell_indices.extend(cells)
        if len({len(c) for c in cells}) != 1:
            raise ValueError("Unbalanced within-scale comparison")
        cells = np.array(cells)
        g, n = cells.shape
        # Resample physical configurations within each size, then cases within configuration.
        cdraw = rng.integers(g, size=(10000, g, 1))
        idraw = rng.integers(n, size=(10000, g, n))
        draws.append(cells[cdraw, idraw].reshape(10000, -1))
    picks = np.concatenate(draws, axis=1)
    signs = rng.choice([-1.0, 1.0], size=(40000, len(cell_indices)))
    return cell_indices, picks, signs


def _contrast(delta, cell_indices, picks, signs):
    ci = np.percentile(delta[picks].mean(axis=1), [2.5, 97.5])
    contributions = np.array([delta[ids].sum() / len(delta) for ids in cell_indices])
    p = (
        1 + np.count_nonzero(np.abs(signs @ contributions) >= abs(delta.mean()) - 1e-12)
    ) / (len(signs) + 1)
    return dict(
        primary_minus_method=float(delta.mean()),
        ci95_low=float(ci[0]),
        ci95_high=float(ci[1]),
        wins=int((delta < -EPS).sum()),
        ties=int((abs(delta) <= EPS).sum()),
        losses=int((delta > EPS).sum()),
        paired_p=float(p),
    )


def _holm(rows):
    ordered = sorted(rows, key=lambda r: r["paired_p"])
    running = 0.0
    for i, row in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * row["paired_p"]))
        row["holm_p"] = running


def stats(records, primary=PRIMARY):
    """Original primary-versus-controls family, including its historical CSV layout."""
    methods, cases, index, values = _panel(records)
    best = np.min(list(values.values()), axis=0)
    sampling = _resampling(index, cases, primary)
    rows = []
    for method in methods:
        v = values[method]
        rows.append(
            dict(
                method=method,
                mean_tardiness=float(v.mean()),
                case_best=int((v <= best + EPS).sum()),
                cases=len(cases),
                **_contrast(values[primary] - v, *sampling),
                holm_p=1.0,
                mean_case_p95_ms=mean(index[method, c]["p95_ms"] for c in cases),
                mean_decision_ms_per_case=mean(
                    index[method, c]["decision_ms"] for c in cases
                ),
            )
        )
    _holm([r for r in rows if r["method"] != primary])
    return sorted(rows, key=lambda r: (r["mean_tardiness"], r["method"]))


def all_pairs(records, first):
    """One retrospective family over all unordered pairs. Negative differences favor A."""
    methods, cases, index, values = _panel(records)
    sampling = _resampling(index, cases, first)
    order = [first, *(m for m in methods if m != first)]
    rows = []
    for a, b in combinations(order, 2):
        contrast = _contrast(values[a] - values[b], *sampling)
        rows.append(
            dict(
                method_a=a,
                method_b=b,
                cases=len(cases),
                mean_a_minus_b_minutes=contrast["primary_minus_method"],
                ci95_low=contrast["ci95_low"],
                ci95_high=contrast["ci95_high"],
                a_wins=contrast["wins"],
                ties=contrast["ties"],
                b_wins=contrast["losses"],
                paired_p=contrast["paired_p"],
                holm_p=1.0,
                holm_family_size=len(methods) * (len(methods) - 1) // 2,
                analysis="post_hoc",
            )
        )
    _holm(rows)
    return rows


def paired_seed_contrasts(records, arms, seeds, contrasts):
    """Paired seed differences within case, then case-equal, size-stratified inference."""
    index = {}
    cases = sorted({r["case"] for r in records})
    for row in records:
        key = (row["method"], int(row["design_seed"]), row["case"])
        if key in index:
            raise ValueError("Duplicate method-seed-case result")
        index[key] = row
    if not cases or set(index) != {
        (m, s, c) for m in arms for s in seeds for c in cases
    }:
        raise ValueError("Incomplete method-seed-case rectangle")
    metadata = {(arms[0], c): index[arms[0], seeds[0], c] for c in cases}
    for (_, _, case), row in index.items():
        if any(row[k] != metadata[arms[0], case][k] for k in ("size", "cell")):
            raise ValueError("Inconsistent physical configuration across pairs")
    sampling = _resampling(metadata, cases, arms[0])
    comparisons, per_seed = [], []
    for a, b in contrasts:
        delta = np.array(
            [
                [
                    float(index[a, s, c]["mean_tardiness"])
                    - float(index[b, s, c]["mean_tardiness"])
                    for c in cases
                ]
                for s in seeds
            ]
        )
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite paired score")
        per_seed.extend(
            dict(
                method_a=a,
                method_b=b,
                design_seed=s,
                cases=len(cases),
                a_minus_b_minutes=float(d.mean()),
            )
            for s, d in zip(seeds, delta, strict=True)
        )
        summary = _contrast(delta.mean(axis=0), *sampling)
        comparisons.append(
            dict(
                method_a=a,
                method_b=b,
                seeds=len(seeds),
                cases=len(cases),
                a_minus_b_minutes=summary.pop("primary_minus_method"),
                **summary,
                holm_family_size=len(contrasts),
            )
        )
    _holm(comparisons)
    return comparisons, per_seed
