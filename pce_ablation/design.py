"""A5. Recreate uniform random draws and recover the budget-matched frozen winner."""

from random import Random

from pce2.engine import require
from pce2.panels import design_seed
from pce2.policy import DEFAULT
from pce2.search import FIELDS, INTEGERS
from pce_current.policy import FIXED, validate
from rhca.config import ROOT
from rhca.util import json_digest, read_json, seed_for

SELECTIONS = ROOT / "results" / "ablation" / "random-search.json"

# Observed cost of one complete candidate evaluation in the original search.
# These are historical charges, independent of the published test panels.
DEVELOPMENT_ORDERS = 4128
VALIDATION_ORDERS = 3300


def generate(plan):
    rng = Random(plan["seed"])
    proposals = [DEFAULT | FIXED]
    for _ in range(plan["candidates"]):
        p = {
            k: (rng.randint if k in INTEGERS else rng.uniform)(lo, hi)
            for k, (lo, hi) in FIELDS.items()
            if k not in FIXED
        }
        proposals.append(p | FIXED)
    require(len(set(map(json_digest, proposals))) == len(proposals), "Repeated draw")
    return proposals


def selected(index, usage):
    """Validate the archived budget and candidate identity without refitting on test scores."""
    trials = read_json(SELECTIONS)
    require(len(trials) == 10 and index in range(10), "Expected ten A5 designs")
    trial = trials[index]
    plan = trial["budget"]
    expected_seed = seed_for(f"restricted/a5/{design_seed('formal', 'r2', index)}")
    n, k = plan["candidates"], plan["finalists"]
    # Both stages evaluated the reference as well as their candidate list.
    charged = (n + 1) * DEVELOPMENT_ORDERS + (k + 1) * VALIDATION_ORDERS
    require(
        trial["index"] == index
        and plan["seed"] == expected_seed
        and 9 <= k <= n <= 27
        and charged == plan["simulated_orders"] == usage["simulated_orders"],
        "Incorrect A5 budget or seed",
    )
    shortlist = trial["shortlist"]
    require(
        len(set(shortlist)) == len(shortlist) == k
        and set(shortlist) <= set(range(1, n + 1))
        and trial["winner"] in shortlist,
        "Invalid A5 shortlist",
    )
    winner = generate(plan)[trial["winner"]]
    require(winner == trial["program"], "A5 winner differs from the random draw")
    validate(winner)
    return winner
