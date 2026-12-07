#!/usr/bin/env python3
"""Derived statistics of the manuscript, recomputed from the released results and run records.

Run from the code repository root:

    python paper_assets/scripts/derive.py

Inputs (read only):
  outputs/manuscript/                          paper method, deployed program, pre-specified contrasts, candidates
  outputs/pce-ablation-v1/                     per-case scores of the eleven deployed programs and of the nine design runs,
                                               search curves and selection scores of the second study
  outputs/formal-v4/formal/                    search curves and selection scores of the first study
  outputs/paper/design-seeds.csv               per-run test and transfer means of the first study
  reproducibility/pce-ablation-v1/pce-run-records.tar.gz   round records of the nine design runs
  outputs/formal-v4/formal/inner-receipts.csv, design-budgets.csv   inner requests and edit counts of the first study
Outputs: paper_assets/derived/*.csv and *.json.

The tests are the study's own code (agent/formal/statistics.py): two-level stratified bootstrap intervals
(physical configurations within sizes, cases within configurations) and configuration-level sign-permutation
tests with Holm's correction. The comparisons of the deployed PCE program with the ten other deployed programs
are post hoc: the method was chosen after the results of the second study were available. Published result
files are not modified.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.formal.protocol import EPS  # noqa: E402
from agent.formal.statistics import stats  # noqa: E402

MAN = REPO / "outputs" / "manuscript"
ABL = REPO / "outputs" / "pce-ablation-v1"
F4 = REPO / "outputs" / "formal-v4" / "formal"
OLD = REPO / "outputs" / "paper"
RECORDS = REPO / "reproducibility" / "pce-ablation-v1" / "pce-run-records.tar.gz"
OUT = REPO / "paper_assets" / "derived"
PCE = "pce-incumbent-only"
ARMS = ("fixed-pooled", PCE, "pce-u-only")
SEEDS = (101, 211, 307)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        names = list(dict.fromkeys(k for r in rows for k in r))   # a count missing from a row is zero
        w = csv.DictWriter(f, fieldnames=names, restval=0)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / name} ({len(rows)} rows)")


def write_json(name: str, value) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT / name}")


def case_records(path: Path) -> list[dict]:
    return [dict(method=r["method"], case=r["case"], cell=r["cell"], size=r["size"],
                 mean_tardiness=float(r["mean_tardiness"]), p95_ms=float(r["p95_ms"]),
                 decision_ms=float(r["decision_ms"]), source=r["source"]) for r in read_csv(path)]


def factors(cell: str) -> dict:
    """S-D1-65-50 -> size S, scenario D1, load ratio 0.65, relocation multiplier 0.5."""
    size, scenario, load, reloc = cell.split("-")
    return dict(size=size, scenario=scenario, load=f"0.{load}", relocation=f"{int(reloc) / 100:.1f}")


# ------------------------------------------------------------------ deployed programs
def deployed() -> None:
    panels = {"blind": case_records(ABL / "blind" / "deployment-cases.csv"),
              "transfer": case_records(ABL / "transfer" / "deployment-cases.csv")}
    rows, by_size, times = [], [], []
    for panel, records in panels.items():
        rows += [dict(panel=panel, **r) for r in stats(records, primary=PCE)]
        for size in sorted({r["size"] for r in records}):
            part = [r for r in records if r["size"] == size]
            by_size += [dict(panel=panel, size=size, **r) for r in stats(part, primary=PCE)]
        group = defaultdict(list)
        for r in records:
            group[r["method"], r["size"]].append(r)
            group[r["method"], "all"].append(r)
        times += [dict(panel=panel, method=m, size=s, cases=len(v),
                       max_case_p95_ms=max(x["p95_ms"] for x in v),
                       mean_case_p95_ms=mean(x["p95_ms"] for x in v),
                       mean_decision_s_per_case=mean(x["decision_ms"] for x in v) / 1000.0)
                  for (m, s), v in sorted(group.items())]
    write("deployed-vs-pce.csv", rows)
    write("deployed-by-size.csv", by_size)
    write("decision-times.csv", times)

    blind = panels["blind"]
    by = {(r["method"], r["case"]): r for r in blind}
    cases = sorted({r["case"] for r in blind})
    others = sorted({r["method"] for r in blind} - {PCE})
    diffs = []
    for c in cases:
        ref = by[PCE, c]
        for m in others:
            other = by[m, c]["mean_tardiness"]
            diffs.append(dict(case=c, **factors(ref["cell"]), method=m,
                              pce_minus_method=ref["mean_tardiness"] - other,
                              relative=(ref["mean_tardiness"] - other) / other if other > 0 else 0.0))
    write("paired-differences.csv", diffs)

    acc = defaultdict(list)
    for r in blind:
        for factor, level in factors(r["cell"]).items():
            acc[r["method"], factor, level].append(r["mean_tardiness"])
    write("factor-means.csv", [dict(method=m, factor=f, level=lv, cases=len(v), mean_tardiness=mean(v))
                               for (m, f, lv), v in sorted(acc.items())])


# ------------------------------------------------------------------ search curves
def curves() -> None:
    """Archive-best program after every round (selection rule on the 144 selection cases) and its scores on
    the selection panel (the freeze criterion) and on the 36 diagnostic cases (no decision uses them)."""
    rows = []
    for study, folder, keep in (("pce-ablation-v1", ABL, ARMS),
                                ("formal-v4", F4, ("fixed-pooled", "always", "adaptive", "random-workflow",
                                                   "eoh", "evodr"))):
        scores = json.loads((folder / "freeze.json").read_text(encoding="utf-8"))["scores"]
        for r in read_csv(folder / "search-curves.csv"):
            if r["method"] not in keep:
                continue
            rows.append(dict(study=study, method=r["method"], seed=int(r["seed"]), generation=int(r["generation"]),
                             charged_episodes=int(r["charged_episodes"]), solver=r["solver"],
                             diagnostic=float(r["diagnostic_tardiness"]), selection=scores[r["solver"]]))
    rows.sort(key=lambda r: (r["study"], r["method"], r["seed"], r["generation"]))
    for r in rows:   # the selection score of the archive-best program never rises from one round to the next
        prev = next((x for x in rows if x["study"] == r["study"] and x["method"] == r["method"]
                     and x["seed"] == r["seed"] and x["generation"] == r["generation"] - 1), None)
        assert prev is None or r["selection"] <= prev["selection"] + EPS, f"selection curve rises: {r}"
    write("curves.csv", rows)


# ------------------------------------------------------------------ per-run means
def seed_means() -> None:
    rows = []
    for r in read_csv(MAN / "by-seed.csv"):
        rows.append(dict(study="pce-ablation-v1", panel=r["panel"], method=r["method"], design_seed=int(r["design_seed"]),
                         mean_tardiness=float(r["mean_tardiness"])))
    for r in read_csv(OLD / "design-seeds.csv"):
        rows.append(dict(study="formal-v4", panel=r["panel"], method=r["method"], design_seed=int(r["design_seed"]),
                         mean_tardiness=float(r["mean_tardiness"])))
    write("seed-means.csv", rows)


# ------------------------------------------------------------------ round records
def switches(p) -> list[str]:
    return [p["switch"], *switches(p["then"]), *switches(p["else"])] if isinstance(p, dict) and "switch" in p else []


def leaves(p) -> int:
    return leaves(p["then"]) + leaves(p["else"]) if isinstance(p, dict) and "switch" in p else 1


def rounds() -> dict:
    found = {}
    with tarfile.open(RECORDS, "r:gz") as tar:
        for member in tar.getmembers():
            m = re.fullmatch(r"\./variants/([^/]+)/seed-(\d+)/r(\d+)/round\.json", member.name)
            if m:
                found[m.group(1), int(m.group(2)), int(m.group(3))] = json.load(tar.extractfile(member))
    assert set(found) == {(a, s, g) for a in ARMS for s in SEEDS for g in range(1, 31)}, "round records incomplete"
    return found


def mechanism() -> None:
    records = rounds()
    freeze = json.loads((ABL / "freeze.json").read_text(encoding="utf-8"))
    catalog, scores = freeze["catalog"], freeze["scores"]
    arms, promoted = [], []
    for arm in ARMS:
        c = Counter()
        origin = {}
        for seed in SEEDS:
            for g in range(1, 31):
                d = records[arm, seed, g]
                version, operator = {}, {}
                for e in d["edits"]:
                    for v, k in (e.get("versions") or {}).items():
                        version[k] = v
                        operator[k] = e.get("operator")        # the slot operator of this round's edit
                        origin.setdefault((seed, k), (g, v, e.get("operator")))
                    pair = e.get("versions") or {}
                    if "h" in pair:
                        # The size rule of compile_pair may keep only the edited leaf as the first branch of H;
                        # count how often the first branch is the whole unconditional child U.
                        body = d["candidates"][pair["h"]]["evolved"]
                        c["pairs_compiled"] += 1
                        c["pairs_then_is_u"] += body["then"] == d["candidates"][pair["u"]]["evolved"]
                conf = d["confirmation"]
                eligible = set(conf["eligible"])
                c["rounds"] += 1
                for k, q in conf["scores"].items():
                    v = version.get(k)
                    if v is None:
                        continue
                    beats = q["versus_incumbent"]["passes"]
                    c[f"{v}_confirmed"] += 1
                    c[f"{v}_beat_incumbent"] += beats
                    c[f"{v}_eligible"] += k in eligible
                    if v == "h":
                        du = q["versus_u"]["pooled_delta_minutes"]
                        di = q["versus_incumbent"]["pooled_delta_minutes"]
                        c["h_never_on"] += abs(di) <= EPS
                        if beats:
                            c["h_beat_both"] += du < -EPS
                            c["h_tied_u"] += abs(du) <= EPS
                            c["h_worse_than_u"] += du > EPS
                pr = d["promotion"]
                if pr["changed"]:
                    c["incumbent_changes"] += 1
                    c[f"incumbent_changes_{version.get(pr['winner'], 'other')}"] += 1
                    if version.get(pr["winner"]) == "h":
                        # A promoted conditional child is scored against its matched unconditional child on the
                        # promotion cases; a zero difference means the deterministic tie-break chose it.
                        q = pr["scores"][pr["winner"]]
                        tie = abs(q["versus_u"]["delta_minutes"]) <= EPS
                        c["incumbent_changes_h_tied_u"] += tie
                        promoted.append(dict(arm=arm, design_seed=seed, generation=g, operator=operator[pr["winner"]],
                                             confirmation_h_minus_i=conf["scores"][pr["winner"]]["versus_incumbent"]["pooled_delta_minutes"],
                                             confirmation_h_minus_u=conf["scores"][pr["winner"]]["versus_u"]["pooled_delta_minutes"],
                                             promotion_h_minus_i=q["versus_incumbent"]["delta_minutes"],
                                             promotion_h_minus_u=q["versus_u"]["delta_minutes"], tie_break=tie,
                                             h=pr["winner"]))
        archive = set().union(*(set(freeze["eligible"][f"{arm}/{s}"]) for s in SEEDS))
        c["archive"] = len(archive)
        c["archive_with_switch"] = sum(bool(switches(catalog[k]["evolved"])) for k in archive)
        for s in SEEDS:
            k = freeze["runs"][f"{arm}/{s}"]
            g, v, op = origin.get((s, k), (0, "cold", None))
            c[f"frozen_{s}_switches"] = len(switches(catalog[k]["evolved"]))
            c[f"frozen_{s}_version"] = v
            c[f"frozen_{s}_round"] = g
            c[f"frozen_{s}_selection"] = scores[k]
        arms.append(dict(arm=arm, **c))
    write("mechanism-arms.csv", arms)
    write("promoted-h.csv", promoted)

    # Eligible conditional children of PCE against their matched unconditional children on the selection panel,
    # grouped by the sign of the confirmation difference to the matched child.
    rows = []
    for r in read_csv(MAN / "conditional-candidates.csv"):
        if r["confirmation_eligible"] != "True":
            continue
        du = float(r["pooled_h_minus_u_minutes"])
        group = "better" if du < -EPS else ("tied" if abs(du) <= EPS else "worse")
        both = r["h"] in scores and r["matched_u"] in scores
        rows.append(dict(design_seed=int(r["design_seed"]), generation=int(r["generation"]), group=group,
                         confirmation_h_minus_i=float(r["pooled_h_minus_i_minutes"]), confirmation_h_minus_u=du,
                         promotion_winner=r["promotion_winner"] == r["h"],
                         selection_h_minus_u=scores[r["h"]] - scores[r["matched_u"]] if both else "",
                         h=r["h"], matched_u=r["matched_u"]))
    write("eligible-h-vs-u.csv", rows)

    # Lineage of the deployed program: the rounds whose conditional children introduced its switches.
    deployed = json.loads((MAN / "deployment.json").read_text(encoding="utf-8"))
    tree = deployed["descriptor"]["evolved"]
    seed = int(json.loads((MAN / "mechanism.json").read_text(encoding="utf-8"))["deployment_origins"][0]["design_seed"])
    wanted = list(dict.fromkeys(switches(tree)))
    lineage = []
    for g in range(1, 31):
        d = records[PCE, seed, g]
        conf = d["confirmation"]
        for e in d["edits"]:
            h = (e.get("versions") or {}).get("h")
            if h is None or h not in conf["scores"]:
                continue
            body = d["candidates"][h]["evolved"]
            new = body["switch"] if "switch" in body else None
            if new in wanted and not any(x["condition"] == new for x in lineage):
                q = conf["scores"][h]
                pq = d["promotion"]["scores"].get(h, {})
                lineage.append(dict(design_seed=seed, generation=g, operator=e.get("operator"), condition=new,
                                    confirmation_h_minus_i=q["versus_incumbent"]["pooled_delta_minutes"],
                                    confirmation_h_minus_u=q["versus_u"]["pooled_delta_minutes"],
                                    eligible=h in conf["eligible"], promoted=d["promotion"]["winner"] == h,
                                    promotion_h_minus_i=pq.get("versus_incumbent", {}).get("delta_minutes", ""),
                                    promotion_h_minus_u=pq.get("versus_u", {}).get("delta_minutes", ""),
                                    h=h))
    assert [x["condition"] for x in lineage] and set(x["condition"] for x in lineage) == set(wanted), \
        f"lineage incomplete: {wanted} vs {[x['condition'] for x in lineage]}"
    write("deployed-lineage.csv", lineage)
    write_json("deployed-structure.json", dict(switches=len(switches(tree)), leaves=leaves(tree), conditions=wanted))


# ------------------------------------------------------------------ agents, slots and round limits
def search() -> None:
    """Calls of the two agents, edits by slot operator and use of the round limits.

    Second study: the round records. First study: the released receipts of the inner requests and the per-round
    design budgets, whose columns are defined from the same record fields (agent/formal/publication.py)."""
    records = rounds()
    calls, stats, slots, use = [], [], [], []
    for arm in ARMS:
        role = defaultdict(list)
        c = Counter()
        op = defaultdict(Counter)
        per_round = defaultdict(list)
        for seed in SEEDS:
            for g in range(1, 31):
                d = records[arm, seed, g]
                for i in d["inner"]:
                    reasoning = i["receipt"]["usage"]["completion_tokens_details"]["reasoning_tokens"]
                    role[i["role"]].append((i["output_tokens"], i["max_tokens"], i["receipt"]["finish_reason"], reasoning))
                diag = d["diagnosis"]
                valid = diag["hypothesis"] is not None
                long = (not valid) and next(i for i in d["inner"] if i["role"] == "diagnosis")["receipt"]["finish_reason"] == "stop"
                children = sum(len(e.get("versions") or {}) for e in d["edits"])
                changed = bool(d["promotion"]["changed"])
                c["rounds"] += 1
                c["requested_edits"] += len(d["slots"])
                c["compiled_edits"] += len(d["edits"])
                c["rounds_without_edit"] += not d["edits"]
                c["simulated_children"] += d["feedback"]["discovery_valid"]
                c["eligible"] += d["feedback"]["eligible"]
                c["incumbent_changes"] += changed
                c["hypothesis_valid"] += valid
                c["hypothesis_too_long"] += long
                c["changes_with_hypothesis"] += changed and valid
                c["changes_without_hypothesis"] += changed and not valid
                version = {}
                for task in d["slots"]:
                    op[task["operator"]]["requested"] += 1
                for e in d["edits"]:
                    op[e["operator"]]["compiled"] += 1
                    for v, k in (e.get("versions") or {}).items():
                        version[k] = (e["operator"], v)
                for slot in d["discovery"]["shortlisted"]:
                    op[next(t["operator"] for t in d["slots"] if t["slot"] == slot)]["forwarded"] += 1
                for k in d["confirmation"]["eligible"]:
                    op[version[k][0]][f"eligible_{version[k][1]}"] += 1
                if changed:
                    op[version[d["promotion"]["winner"]][0]][f"incumbent_{version[d['promotion']['winner']][1]}"] += 1
                per_round["calls"].append(d["budget"]["calls"])
                per_round["output_tokens"].append(d["budget"]["output_tokens"])
                per_round["children"].append(children)
                per_round["candidate_episodes"].append(d["budget"]["candidate_episodes"])
                per_round["promotion_episodes"].append(d["budget"]["promotion_episodes"])
                per_round["population"].append(len(d["population"]))
        for name, v in role.items():
            assert len({x[1] for x in v}) == 1
            cut = [x for x in v if x[2] == "length"]
            assert all(x[0] == x[1] for x in cut) and not any(x[0] == x[1] for x in v if x[2] != "length"), \
                "a reply is cut exactly when it reaches its output cap"
            calls.append(dict(study="pce-ablation-v1", method=arm, role=name, calls=len(v), cap=v[0][1],
                              cut_at_cap=len(cut), mean_output_tokens=mean(x[0] for x in v),
                              max_output_tokens=max(x[0] for x in v),
                              reasoning_tokens_cut=sum(x[3] for x in cut), output_tokens_cut=sum(x[0] for x in cut),
                              reasoning_tokens_complete=sum(x[3] for x in v if x[2] != "length"),
                              output_tokens_complete=sum(x[0] for x in v if x[2] != "length")))
        stats.append(dict(study="pce-ablation-v1", method=arm, **c))
        slots += [dict(arm=arm, operator=k, **v) for k, v in op.items()]
        use += [dict(arm=arm, quantity=k, mean=mean(v), max=max(v), at_max=sum(x == max(v) for x in v), rounds=len(v))
                for k, v in per_round.items()]
    role = defaultdict(list)
    for r in read_csv(F4 / "inner-receipts.csv"):
        parts = r["path"].split("/")                 # variants/<method>/seed-<s>/r<gg>/inner/<nn-role>/response.json
        role[parts[1], parts[5][3:]].append((int(r["output_tokens"] or 0), r["finish_reason"]))
    for (m, name), v in sorted(role.items()):
        calls.append(dict(study="formal-v4", method=m, role=name, calls=len(v), cap="",
                          cut_at_cap=sum(x[1] == "length" for x in v), mean_output_tokens=mean(x[0] for x in v),
                          max_output_tokens=max(x[0] for x in v)))
    acc = defaultdict(Counter)
    for r in read_csv(F4 / "design-budgets.csv"):
        c = acc[r["method"]]
        c["rounds"] += 1
        c["requested_edits"] += int(r["requested_edits"])
        c["compiled_edits"] += int(r["compiled_edits"])
        c["rounds_without_edit"] += int(r["compiled_edits"]) == 0
        c["simulated_children"] += int(r["valid_discovery_programs"])
        c["eligible"] += int(r["confirmation_eligible"])
        c["incumbent_changes"] += int(r["changed_incumbent"])
    stats += [dict(study="formal-v4", method=m, **c) for m, c in sorted(acc.items())]
    write("agent-calls.csv", calls)
    write("search-stats.csv", stats)
    write("slot-operators.csv", slots)
    write("round-use.csv", use)


def main() -> None:
    deployed()
    curves()
    seed_means()
    mechanism()
    search()


if __name__ == "__main__":
    main()
