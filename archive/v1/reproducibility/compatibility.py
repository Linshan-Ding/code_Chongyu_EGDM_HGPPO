"""Exercise the refactored selectors and frozen solvers against existing evidence."""

from pathlib import Path
from tempfile import TemporaryDirectory

from agent.formal.evolution import archive_candidates, replay_round
from agent.formal.protocol import GENERATIVE, RULES, register
from agent.formal.selection import choose, deployed
from agent.formal.simulation import descriptor_key, packed_read, simulate, witness_path
from agent.paper.storage import read_json

from .formal_v4_paper import PAPER_METHOD


def check_current_code(work):
    reg = read_json(work / "registry.json")
    frozen = read_json(work / "freeze.json")
    scores, catalog = frozen["scores"], frozen["catalog"]
    pools = {}
    checked_rounds = 0
    for method in GENERATIVE:
        options = set()
        for seed in reg["seeds"]:
            generations = (
                range(1, reg["rounds"] + 1)
                if method == PAPER_METHOD
                else [reg["rounds"]]
            )
            for generation in generations:
                # Recompilation uses sealed model responses and cached development episodes.
                replay_round(work, reg, method, seed, generation)
                checked_rounds += 1
            labels = archive_candidates(work, method, seed, reg["rounds"])
            if set(labels) != set(frozen["eligible"][f"{method}/{seed}"]):
                raise ValueError(f"Eligible archive changed for {method}/{seed}")
            if choose(labels, scores) != frozen["runs"][f"{method}/{seed}"]:
                raise ValueError(f"Selected program changed for {method}/{seed}")
            options.update(labels)
        pools[method] = options
    pools["Graph-Residual"] = [
        frozen["runs"][f"Graph-Residual/{s}"] for s in reg["seeds"]
    ]
    rules = read_json(work / "tuning/selected.json")
    for m in RULES:
        pools[m] = [descriptor_key(d) for d in rules[m]["shortlist"]]
    selected = {
        m: choose({k: catalog[k] for k in keys}, scores) for m, keys in pools.items()
    }
    if selected != frozen["methods"]:
        raise ValueError("Selection on the 144 archived cases changed a deployment")

    spec = reg["panels"]["blind"][0]
    matches = {}
    with TemporaryDirectory(dir=work) as temp:
        if register(Path(temp), "formal") != reg:
            raise ValueError("Reconstructed registration differs from the completed study")
        for method, key in selected.items():
            for desc in deployed(catalog[key], reg["online_seeds"]):
                solver = descriptor_key(desc)
                archived = packed_read(witness_path(work, solver, spec["instance_id"]))
                target = Path(temp) / f"{solver}.json.gz"
                row = simulate(work, spec, desc, target, archived["row"]["identity"])
                result = packed_read(target)
                if (
                    result["actions"] != archived["actions"]
                    or result["orders"] != archived["orders"]
                    or row["trace"] != archived["row"]["trace"]
                    or row["z"] != archived["row"]["z"]
                ):
                    raise ValueError(
                        f"Frozen solver diverged on the archived case: {method}/{solver}"
                    )
                matches[f"{method}/{desc['seed']}"] = {
                    "trace": row["trace"],
                    "events": row["events"],
                }
    return {
        "registration_matches_original": True,
        "recompiled_rounds": checked_rounds,
        "reselected_methods": len(selected),
        "case": spec["instance_id"],
        "deployment_replays": matches,
    }
