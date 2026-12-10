"""Regime-resolved evidence about the incumbent program (component K3).

The event log of an episode attributes the tardiness of the episode to the
states in which it accrued (rhca/episode.py). From the logs of the incumbent
on the validation cases this module builds what the diagnosis agent reads:

  classes   mean tardiness by size, scenario, load level and relocation level
  leaves    share of events and of accrued tardiness per leaf of the incumbent
  regimes   per state feature: quantiles over events, and the share of events
            and of accrued tardiness in each quartile range
  static    range of the case-level features over the cases

The score-only variant (ablation of K3) keeps the mean tardiness alone.
"""

import numpy as np

from rhca.dsl.equivalence import FIRST_FEATURE, selector
from rhca.dsl.features import DYNAMIC, OBS, STATIC

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


def _round(value, digits=4):
    return round(float(value), digits)


def classes(cases, values):
    """Mean tardiness by case class."""
    out = {}
    for label, field in (("size", "scale"), ("scenario", "scenario"), ("load", "load_ratio"),
                         ("relocation", "relocation_multiplier")):
        groups = {}
        for spec, z in zip(cases, values, strict=True):
            groups.setdefault(str(spec["parameters"][field]), []).append(z)
        out[label] = {name: _round(np.mean(zs), 3) for name, zs in sorted(groups.items())}
    return out


def regimes(logs):
    """Quantiles of every state feature and the tardiness accrued per quartile range."""
    rows = np.concatenate([np.asarray(log, dtype=float) for log in logs if len(log)])
    accrual = rows[:, 1]
    total = float(accrual.sum())
    out = {}
    for name in DYNAMIC:
        values = rows[:, FIRST_FEATURE + OBS.index(name)]
        cuts = np.quantile(values, QUANTILES)
        quartiles = cuts[1:4]
        bins = np.searchsorted(quartiles, values, side="left")  # 0..3: value <= q25, ..., > q75
        ranges = []
        for b, label in enumerate(("<= q25", "q25..q50", "q50..q75", "> q75")):
            mask = bins == b
            ranges.append({
                "range": label,
                "events_share": _round(mask.mean()),
                "tardiness_share": _round(accrual[mask].sum() / total) if total > 0 else 0.0,
            })
        out[name] = {
            "quantiles": {f"q{round(100 * q)}": _round(c) for q, c in zip(QUANTILES, cuts)},
            "ranges": ranges,
        }
    return out


def static_ranges(logs):
    """Minimum, median and maximum of the case-level features over the cases."""
    firsts = np.array([log[0][FIRST_FEATURE:FIRST_FEATURE + len(STATIC)] for log in logs if len(log)])
    return {
        name: {"min": _round(firsts[:, i].min()), "median": _round(np.median(firsts[:, i])),
               "max": _round(firsts[:, i].max())}
        for i, name in enumerate(STATIC)
    }


def leaf_usage(tree, logs):
    """Share of events and of accrued tardiness per leaf (``sites`` order)."""
    pick = selector(tree)
    events, accrual = {}, {}
    for log in logs:
        for entry in log:
            leaf = pick(entry[FIRST_FEATURE:])[0]
            events[leaf] = events.get(leaf, 0) + 1
            accrual[leaf] = accrual.get(leaf, 0.0) + entry[1]
    count, total = sum(events.values()), sum(accrual.values())
    return [
        {"leaf": leaf, "events_share": _round(events[leaf] / count),
         "tardiness_share": _round(accrual[leaf] / total) if total > 0 else 0.0}
        for leaf in sorted(events)
    ]


def incumbent_evidence(tree, cases, values, logs, *, resolved=True):
    """Evidence packet about the incumbent on the validation cases."""
    packet = {"mean_tardiness_minutes": _round(np.mean(values), 3)}
    if not resolved:
        return packet
    packet.update(
        by_case_class=classes(cases, values),
        leaves=leaf_usage(tree, logs),
        state_features=regimes(logs),
        case_features=static_ranges(logs),
    )
    return packet


def edit_history(entries, *, resolved=True, rounds=4):
    """The recent edits and what the evaluation found, for the next diagnosis.

    ``entries`` are the per-edit summaries of the round records. The
    score-only variant keeps the effect estimates and drops the coverage.
    """
    out = []
    last = max((e["round"] for e in entries), default=0)
    for e in entries:
        if e["round"] <= last - rounds:
            continue
        item = {k: e[k] for k in ("round", "operator", "target", "changes", "idea", "outcome")
                if k in e}
        if "condition" in e:
            item["condition"] = e["condition"]
        for child in ("unconditional", "conditional"):
            if child in e:
                keys = ("stage", "estimate_minutes", "validation_difference_minutes", "p_value")
                if resolved:
                    keys += ("switching_cases_share", "positive_events_share")
                item[child] = {k: e[child][k] for k in keys if k in e[child]}
        out.append(item)
    return out
