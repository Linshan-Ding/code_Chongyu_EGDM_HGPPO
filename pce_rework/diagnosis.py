"""Read-only audit of the archived DeepSeek batch and a parser counterfactual."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from pce_rework.panels import OPPONENTS, SOURCE
from rhca.config import ROOT
from rhca.llm import parse_reply
from rhca.search.evaluation import Evaluator
from rhca.search.pce import PCE
from rhca.util import immutable, read_json


def parse_audit(folder):
    # Test the same slots and donor IDs with exactly one extra metadata check.
    counts = Counter()
    reasons = Counter()
    replay = PCE.__new__(PCE)
    replay.s = {"conditional": True}
    replay.ev = Evaluator(folder, 0)
    for path in sorted(folder.glob("run-*/records/round-*.json")):
        row = read_json(path)
        info = row["design"]
        errors = info.get("design_errors", {})
        counts["rounds"] += 1
        counts["initial_errors"] += len(errors)
        candidates = {int(k) for k, v in errors.items() if v == "unexpected edit fields: operator"}
        if not candidates:
            continue
        counts["operator"] += len(candidates)
        calls = path.parent.parent / "calls"
        call = calls / f"r{row['round']:03d}-design"
        response = read_json(call / "response.json")
        packet = json.loads(read_json(call / "request.json")["messages"][-1]["content"])
        reply, _ = parse_reply(response["answer"], response["receipt"]["finish_reason"])
        wanted = {s["slot"]: s for s in packet["slots"]}
        donors = [replay.ev.key(d["program"]) for d in packet["donors"]]
        fixed = set()
        for edit in reply["edits"]:
            if not isinstance(edit, dict):
                continue
            n = edit.get("slot")
            if type(n) is not int or n not in candidates or n in fixed:
                continue
            if edit.get("operator") != wanted[n]["operator"]:
                continue
            body = {k:v for k,v in edit.items() if k != "operator"}
            try:
                replay.compile(body, wanted[n], packet["incumbent"]["program"], donors)
            except (ValueError, TypeError, ArithmeticError) as exc:
                reasons[str(exc)[:120]] += 1
                continue
            fixed.add(n)
        counts["recovered"] += len(fixed)
        if len(fixed) == len(errors) and (calls / f"r{row['round']:03d}-repair/response.json").is_file():
            counts["repair_avoidable_on_fixed_path"] += 1
    return dict(counts, secondary_errors=dict(reasons))


def path_effects(folder, trajectories, method):
    """Describe, without re-selection, which accepted steps moved the endpoint."""
    grouped = defaultdict(list)
    runs = [r for r in trajectories if r["method"] == method]
    for run in runs:
        path = folder / f"run-{run['index']:02d}" / "records"
        transitions = {}
        for file in sorted(path.glob("round-*.json")):
            r = read_json(file)
            for edit in r.get("edits", []):
                for kind in ("unconditional", "conditional"):
                    if edit.get(kind, {}).get("stage") == "promoted":
                        transitions[edit[kind]["program"]] = kind
        for a, b in zip(run["steps"], run["steps"][1:]):
            grouped[transitions.get(b["program"], "other")].append(
                b["test_mean_tardiness"] - a["test_mean_tardiness"])
    gain = fmean(r["steps"][-1]["test_mean_tardiness"] - r["steps"][0]["test_mean_tardiness"]
                 for r in runs)
    if abs(sum(sum(v) for v in grouped.values())/len(runs) - gain) > 1e-8:
        raise ValueError("Promotion deltas do not add to the net change")
    return {k:{"count": len(v), "per_design": sum(v)/len(runs), "deteriorations": sum(x>1e-9 for x in v)}
            for k,v in grouped.items()}


def analyse(home):
    root = Path(home) / "collected/runs/confirmatory"
    a = read_json(root / "analysis/analysis.json")
    study = a["panels"]["confirmatory"]
    trajectories = read_json(root / "evaluation/confirmatory-trajectories.json")["runs"]
    evaluation = read_json(root / "evaluation/confirmatory.json")
    ranking = sorted((v for v in study["summary"] if v["kind"] == "method"), key=lambda v:v["mean"])
    results = {}
    for m in (*OPPONENTS, "pce-single-agent", "pce-fixed"):
        folder = root / "design" / m
        records = [read_json(path) for path in sorted(folder.glob("run-*/result.json"))]
        usage = next(entry for entry in a["usage"] if entry["method"] == m)
        charges = Counter(c["role"] for r in records for c in r["charges"])
        matrix = [evaluation["solvers"][r["solver"]]["z"] for r in evaluation["runs"] if r["method"] == m]
        summary = next(entry for entry in ranking if entry["solver"] == m)
        gen = next(entry for entry in a["panels"]["generalisation"]["summary"] if entry["solver"] == m)
        fields = {}
        for key in ("scenario", "size", "load", "relocation"):
            cols = [c[key] for c in evaluation["cases"]]
            fields[key] = {str(g): fmean(z for row in matrix for z, grp in zip(row, cols, strict=True) if grp == g)
                           for g in sorted(set(cols))}
        steps = [(x,y) for row in trajectories if row["method"] == m
                 for x, y in zip(row["steps"], row["steps"][1:])
                 if y["validation_mean_tardiness"] is not None and x["validation_mean_tardiness"] is not None
                 and y["validation_mean_tardiness"] < x["validation_mean_tardiness"] - 1e-9]
        results[m] = {"rank": ranking.index(summary)+1, "n": len(matrix), "mean": summary["mean"], "sd": summary["sd"],
                          "generalisation": gen["mean"], "by_part": gen["by_part"], "by_factor": fields, "charges": dict(charges),
                          "validation_gains": len(steps), "reversals": sum(y["test_mean_tardiness"] > x["test_mean_tardiness"]
                          + 1e-9 for x, y in steps), "orders": usage["simulated_orders"],
                          "budget_share": usage["simulated_orders"]/usage["budget"]["simulated_orders"],
                          "mechanism": next((r for r in a["mechanism"] if r["method"] == m), {})}
        if m in ("pce", "pce-random-cases"):
            results[m]["parser"] = parse_audit(folder)
    return {"source": SOURCE, "methods_ranked": len(ranking), "methods": results,
            "contrast": next(r for r in study["contrasts"] if r["method"] == "pce-random-cases")}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    digest = analyse(ROOT / "runs" / SOURCE)
    immutable(args.folder / "diagnosis.json", digest)
    original = ROOT / "runs" / SOURCE / "collected/runs/confirmatory"
    paths = read_json(original / "evaluation/confirmatory-trajectories.json")["runs"]
    immutable(args.folder / "promotion-deltas.json",
              {m: path_effects(original / "design" / m, paths, m)
               for m in ("pce", "pce-random-cases", "random-edits", "pce-single-agent", "pce-u-only")})
    for m, info in digest["methods"].items():
        print(m, info["mean"], info["validation_gains"], info["reversals"], info["charges"])
        if "parser" in info:
            print(info["by_factor"]["scenario"], {k:v for k,v in info["parser"].items() if k!="secondary_errors"})
