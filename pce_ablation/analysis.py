"""Primary family of paired component contrasts plus descriptive breakdowns."""

import csv
import itertools
import math
from pathlib import Path

import numpy as np

from pce2.analysis import write_csv
from pce2.engine import require
from pce2.panels import ENDPOINTS, mask
from pce_ablation.policy import EDITS, VARIANTS
from pce_ablation.results import OUT, N, values
from pce_current.dataset import OLD
from rhca.study.statistics import bootstrap_difference, holm, strata_of
from rhca.util import seed_for


def exact_paired(differences):
    """All sign assignments of paired run means, two-sided, including ties."""
    seen = abs(math.fsum(differences))
    totals = (
        abs(math.fsum(v * s for v, s in zip(differences, signs, strict=True)))
        for signs in itertools.product((-1, 1), repeat=len(differences))
    )
    return sum(t >= seen - 1e-12 for t in totals) / (2 ** len(differences))


def matrices(records, data, endpoint):
    panel = endpoint.removeprefix("old-") if endpoint.startswith("old-") else "formal"
    cases = data["panels"][panel]["cases"]
    cols = list(range(len(cases))) if panel in OLD else mask(cases, endpoint)
    z = {
        arm: np.asarray([values(t, data, arm, panel)["z"] for t in records])[:, cols]
        for arm in EDITS
    }
    return z, [cases[j] for j in cols]


def tables(records, context):
    data, _, plan = context
    require(
        len(records) == N and list(ENDPOINTS) == plan["primary"],
        "Wrong analysis family",
    )
    summary, contrasts = [], []
    for endpoint in (*ENDPOINTS, "unseen", "tight", *("old-" + key for key in OLD)):
        z, cases = matrices(records, data, endpoint)
        for arm, matrix in z.items():
            diff = matrix - z["A0"]
            delta = diff.mean(axis=1)
            summary.append(
                {
                    "panel": endpoint,
                    "arm": arm,
                    "designs": N,
                    "cases": len(cases),
                    "mean": float(matrix.mean()),
                    "sd": float(matrix.mean(axis=1).std(ddof=1)),
                    "change": float(diff.mean()),
                    "percent": float(100 * diff.mean() / z["A0"].mean()),
                }
            )
            if arm == "A0" or endpoint not in ENDPOINTS:
                continue
            ci = bootstrap_difference(
                diff,
                np.zeros((1, len(cases))),
                strata_of(cases),
                seed=seed_for(f"restricted/ablation/{arm}/{endpoint}"),
                samples=20000,
            )
            contrasts.append(
                {
                    "panel": endpoint,
                    "arm": arm,
                    "difference": ci["difference"],
                    "low": ci["low"],
                    "high": ci["high"],
                    "worse": int(sum(delta > 1e-9)),
                    "tied": int(sum(abs(delta) <= 1e-9)),
                    "better": int(sum(delta < -1e-9)),
                    "p": exact_paired(delta),
                }
            )
    require(len(contrasts) == len(ENDPOINTS) * len(VARIANTS), "Incomplete contrasts")
    for row, adj in zip(contrasts, holm([r["p"] for r in contrasts]), strict=True):
        row["holm_p"] = adj
    return {"summary.csv": summary, "contrasts.csv": contrasts}


def report(records, context, out=OUT, *, write=False):
    results = tables(records, context)
    for name, rows in results.items():
        path = Path(out) / name
        if write:
            write_csv(path, rows)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            saved = list(csv.DictReader(stream))
        require(len(saved) == len(rows), "Table length mismatch")
        for a, b in zip(rows, saved, strict=True):
            require(
                a.keys() == b.keys()
                and all(
                    math.isclose(v, float(b[k]), rel_tol=1e-10, abs_tol=1e-10)
                    if isinstance(v, float)
                    else str(v) == b[k]
                    for k, v in a.items()
                ),
                f"Recomputed table differs from {name}",
            )
    for a in EDITS:
        print(
            a,
            *(
                f"{r['mean']:.3f}"
                for r in results["summary.csv"]
                if r["arm"] == a and r["panel"] in ENDPOINTS
            ),
        )
    print(
        f"Verified {N} design pairs and {len(results['contrasts.csv'])} Holm comparisons."
    )
