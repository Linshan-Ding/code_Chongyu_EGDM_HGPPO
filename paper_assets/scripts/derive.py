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
  paper_assets/derived/twin-replay.csv         offline replay of conditional children and their twins (twin_replay.py)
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
import os
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agent.formal.protocol import EPS  # noqa: E402
from agent.formal.statistics import _contrast, _holm, _panel, _resampling, stats  # noqa: E402

MAN = REPO / "outputs" / "manuscript"
ABL = REPO / "outputs" / "pce-ablation-v1"
F4 = REPO / "outputs" / "formal-v4" / "formal"
OLD = REPO / "outputs" / "paper"
RECORDS = REPO / "reproducibility" / "pce-ablation-v1" / "pce-run-records.tar.gz"
OUT = REPO / "paper_assets" / "derived"
PCE = "pce-incumbent-only"
ARMS = ("fixed-pooled", PCE, "pce-u-only")
SEEDS = (101, 211, 307)
# Size rule of compile_pair in agent/design/framework_edits.py: a program holds at most this many leaves, and a
# pair whose two programs would together exceed it keeps only the edited leaf. The round records are checked
# against this value in mechanism().
LEAF_LIMIT = 12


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


def active_leaf(p):
    """The leaf on the first branch of a program, which the edits of the design agent change."""
    return active_leaf(p["then"]) if isinstance(p, dict) and "switch" in p else p


def with_active_leaf(p, leaf):
    return {**p, "then": with_active_leaf(p["then"], leaf)} if isinstance(p, dict) and "switch" in p else leaf


def flat(leaf: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in leaf.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {prefix + k: v})
    return out


def leaf_edit(parent, twin, operator: str) -> dict:
    """Fields of the active leaf that an edit changes, as {field: [old, new]}; a missing field is None."""
    old, new = flat(active_leaf(parent)), flat(active_leaf(twin))
    whole = operator == "rewrite" or (leaves(twin) == 1 and leaves(parent) > 1)
    assert twin == (active_leaf(twin) if whole else with_active_leaf(parent, active_leaf(twin))), \
        "the unconditional child is not the incumbent with an edited active leaf"
    return {k: [old.get(k), new.get(k)] for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)}


def e_parent(record: dict, h: str) -> str:
    """Hash of the program that the edit behind the conditional child h was applied to."""
    return next(e["parent"] for e in record["edits"] if (e.get("versions") or {}).get("h") == h)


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
        leaf_only = []                                  # (design seed, round, leaves of the incumbent)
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
                        child = d["candidates"][pair["u"]]["evolved"]
                        c["pairs_compiled"] += 1
                        c["pairs_then_is_u"] += body["then"] == child
                        # The same rule replaces the unconditional child itself: when the incumbent with the edited
                        # leaf and the incumbent together exceed LEAF_LIMIT leaves, both children use the edited leaf
                        # alone. A rewrite uses the edited leaf alone by definition and is counted apart.
                        big = 2 * leaves(body["else"]) > LEAF_LIMIT
                        only = leaves(child) == 1 and leaves(body["else"]) > 1
                        if e.get("operator") == "rewrite":
                            c["pairs_rewrite"] += 1
                        else:
                            c["pairs_leaf_only"] += only
                            c["pairs_leaf_only_by_rule"] += only == big
                            if only:
                                leaf_only.append((seed, g, leaves(body["else"])))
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
        row = dict(arm=arm, **c, leaf_limit=LEAF_LIMIT)
        if leaf_only:
            row.update(leaf_only_seeds="+".join(map(str, sorted({s for s, _, _ in leaf_only}))),
                       leaf_only_first_round=min(g for _, g, _ in leaf_only),
                       leaf_only_last_round=max(g for _, g, _ in leaf_only),
                       leaf_only_rounds=len({(s, g) for s, g, _ in leaf_only}),
                       leaf_only_min_leaves=min(n for _, _, n in leaf_only),
                       leaf_only_max_leaves=max(n for _, _, n in leaf_only))
        arms.append(row)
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
        # The round record names the incumbent that the pair was compared with and the outcome of the promotion.
        d = records[PCE, int(r["design_seed"]), int(r["generation"])]
        pr = d["promotion"]
        before = pr["previous_incumbent"]
        outcome = "unchanged" if not pr["changed"] else {r["h"]: "h", r["matched_u"]: "u"}.get(pr["winner"], "other")
        body, twin = d["candidates"][r["h"]]["evolved"], d["candidates"][r["matched_u"]]["evolved"]
        operator = next(e.get("operator") for e in d["edits"] if (e.get("versions") or {}).get("h") == r["h"])
        assert body["then"] == twin and e_parent(d, r["h"]) == before, "pair does not match its round record"
        rows.append(dict(design_seed=int(r["design_seed"]), generation=int(r["generation"]), group=group,
                         confirmation_h_minus_i=float(r["pooled_h_minus_i_minutes"]), confirmation_h_minus_u=du,
                         promotion_winner=r["promotion_winner"] == r["h"],
                         selection_h_minus_u=scores[r["h"]] - scores[r["matched_u"]] if both else "",
                         h=r["h"], matched_u=r["matched_u"],
                         condition=d["candidates"][r["h"]]["evolved"]["switch"], incumbent=before,
                         promotion_outcome=outcome, selection_h=scores.get(r["h"], ""),
                         selection_u=scores.get(r["matched_u"], ""), selection_incumbent=scores.get(before, ""),
                         operator=operator, incumbent_leaves=leaves(body["else"]), u_leaves=leaves(twin),
                         u_leaf_only=operator != "rewrite" and leaves(twin) == 1 and leaves(body["else"]) > 1,
                         edit=json.dumps(leaf_edit(body["else"], twin, operator), ensure_ascii=False)))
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


# ------------------------------------------------------------------ replay of conditional children and their twins
TWIN_PANELS = {"confirmation": 8, "selection": 144, "diagnostic": 36}     # cases of a program per panel
BEHAVIOR = {                                                              # per-case statistics of a schedule
    "moves_per_order": lambda r: int(r["moves"]) / int(r["orders"]),
    "transit_pct": lambda r: 100 * float(r["transit_minutes"]) / (int(r["resources"]) * float(r["makespan"])),
    "hr_pct": lambda r: 100 * int(r["ops_HR"]) / int(r["operations"]),
    "tardy_pct": lambda r: 100 * int(r["tardy_orders"]) / int(r["orders"]),
}


def paired(a: dict, b: dict) -> dict:
    """Paired difference a - b of two programs on common cases, with the interval and the test of the study.

    `a` and `b` map a case to its replay row. The interval comes from the two-level stratified bootstrap and the
    p-value from the sign-permutation test at the level of settings (agent/formal/statistics.py).
    """
    records = [dict(method=m, case=c, size=r["size"], cell=r["setting"], mean_tardiness=float(r["mean_tardiness"]))
               for m, g in (("a", a), ("b", b)) for c, r in g.items()]
    _, cases, index, values = _panel(records)
    out = _contrast(values["a"] - values["b"], *_resampling(index, cases, "a"))
    out["delta"] = out.pop("primary_minus_method")
    return out


def twins() -> None:
    """The replayed conditional children against their unconditional twins (exploratory, designed post hoc).

    A pair is a conditional child that beat the incumbent on the confirmation cases of its round but lost to its
    unconditional twin there. The condition that the child adds is the root switch of its program, so the share of
    decisions at which this condition is on is `root_on / root_calls` of the child. TWIN_PARTIAL=1 keeps the blocks
    of a panel and size that are complete while the replay is still running; nothing of such a run may be committed.
    """
    path = OUT / "twin-replay.csv"
    if not path.exists():
        print(f"skipped the replay summary: {path} is missing (run paper_assets/scripts/twin_replay.py)")
        return
    partial = os.environ.get("TWIN_PARTIAL") == "1"
    rows = read_csv(path)
    meta = {(r["design_seed"], r["generation"]): r for r in read_csv(OUT / "eligible-h-vs-u.csv") if r["group"] == "worse"}
    run_name = {"101": "A", "211": "B", "307": "C"}
    pairs = {f"{run_name[s]}/{g}": r for (s, g), r in meta.items()}
    table = defaultdict(dict)                         # (program, panel) -> case -> row
    for r in rows:
        table[r["program"], r["panel"]][r["case"]] = r
    programs = {r[k] for r in pairs.values() for k in ("h", "matched_u")}
    assert {k for k, _ in table} <= programs and len(programs) == 2 * len(pairs)
    if partial:                                       # keep the blocks of a panel and size that every program has
        for panel in ("selection", "diagnostic"):
            union = {c: r["size"] for k in programs for c, r in table[k, panel].items()}
            whole = {size for size in set(union.values()) if all(
                set(table[k, panel]) >= {c for c, z in union.items() if z == size} for k in programs)}
            for k in programs:
                table[k, panel] = {c: r for c, r in table[k, panel].items() if r["size"] in whole}
            print(f"TWIN_PARTIAL: {panel} uses sizes {sorted(whole)}")
    else:
        for k in programs:
            for panel, n in TWIN_PANELS.items():
                assert len(table[k, panel]) == n, f"{k[:8]} has {len(table[k, panel])} of {n} {panel} cases"
        assert all(r["reproduced"] == "1" for r in rows if r["panel"] != "diagnostic"), \
            "the replay reproduces every recorded confirmation score and every released selection mean"

    def scope_rows(group: dict, scope: str) -> dict:
        return {c: r for c, r in group.items() if scope == "all" or r["size"] == scope}

    summary, family = [], []
    for name, m in sorted(pairs.items(), key=lambda kv: (kv[0][0], int(kv[0][2:]))):
        for panel in TWIN_PANELS:
            for scope in ("all", "S", "M", "L"):
                h, u = scope_rows(table[m["h"], panel], scope), scope_rows(table[m["matched_u"], panel], scope)
                assert set(h) == set(u)
                if not h:
                    continue
                d = [float(h[c]["mean_tardiness"]) - float(u[c]["mean_tardiness"]) for c in sorted(h)]
                share = [int(r["root_on"]) / int(r["root_calls"]) for r in h.values()]
                row = dict(pair=name, run=name[0], round=int(name[2:]), panel=panel, scope=scope, cases=len(d),
                           mean_h=mean(float(r["mean_tardiness"]) for r in h.values()),
                           mean_u=mean(float(r["mean_tardiness"]) for r in u.values()), h_minus_u=mean(d),
                           wins=sum(x < -EPS for x in d), ties=sum(abs(x) <= EPS for x in d),
                           losses=sum(x > EPS for x in d),
                           # share of the decisions of the conditional child at which its new condition is on
                           on_pct=100 * mean(share), on_pct_pooled=100 * sum(int(r["root_on"]) for r in h.values())
                           / sum(int(r["root_calls"]) for r in h.values()),
                           cases_on=sum(x == 1 for x in share), cases_off=sum(x == 0 for x in share),
                           cases_switching=sum(0 < x < 1 for x in share),
                           **{f"{stat}_{role}": mean(f(r) for r in g.values())
                              for stat, f in BEHAVIOR.items() for role, g in (("h", h), ("u", u))})
                if panel != "confirmation" and scope == "all":
                    c = paired(h, u)
                    assert abs(c["delta"] - row["h_minus_u"]) < 1e-9 and (c["wins"], c["ties"], c["losses"]) == \
                        (row["wins"], row["ties"], row["losses"])
                    row.update(ci95_low=c["ci95_low"], ci95_high=c["ci95_high"], paired_p=c["paired_p"])
                    if panel == "selection":
                        family.append(row)
                else:
                    row.update(ci95_low="", ci95_high="", paired_p="")
                row["holm_p"] = ""
                summary.append(row)
    _holm(family)                                     # one family: the selection-panel contrasts of all pairs
    write("twin-summary.csv", summary)

    # Child, twin and the incumbent of their round, where that incumbent is itself one of the replayed programs.
    three = []
    for name, m in sorted(pairs.items(), key=lambda kv: (kv[0][0], int(kv[0][2:]))):
        if m["incumbent"] not in programs:
            continue
        for panel in ("selection", "diagnostic"):
            inc = table[m["incumbent"], panel]
            if not inc:
                continue
            for role, key in (("h", m["h"]), ("u", m["matched_u"])):
                c = paired(table[key, panel], inc)
                three.append(dict(pair=name, panel=panel, scope="all", role=role, cases=len(inc),
                                  mean_incumbent=mean(float(r["mean_tardiness"]) for r in inc.values()),
                                  minus_incumbent=c["delta"], ci95_low=c["ci95_low"], ci95_high=c["ci95_high"],
                                  wins=c["wins"], ties=c["ties"], losses=c["losses"], paired_p=c["paired_p"]))
                for f in ("size", "load"):            # where the difference to the incumbent arises: means only
                    for v in sorted({r[f] for r in inc.values()}):
                        part = [c_ for c_, r in inc.items() if r[f] == v]
                        d = [float(table[key, panel][c_]["mean_tardiness"]) - float(inc[c_]["mean_tardiness"]) for c_ in part]
                        three.append(dict(pair=name, panel=panel, scope=f"{f}={v}", role=role, cases=len(part),
                                          mean_incumbent=mean(float(inc[c_]["mean_tardiness"]) for c_ in part),
                                          minus_incumbent=mean(d), ci95_low="", ci95_high="",
                                          wins=sum(x < -EPS for x in d), ties=sum(abs(x) <= EPS for x in d),
                                          losses=sum(x > EPS for x in d), paired_p=""))
    write("twin-threeway.csv", three)

    # Regimes of the deployed program: the share of its decisions that end in each reachable leaf. Path digits name
    # the branch taken at a switch, 0 where its condition is on and 1 otherwise (twin_replay.py).
    deployed = json.loads((MAN / "deployment.json").read_text(encoding="utf-8"))["solver"]
    regimes = []
    for panel in TWIN_PANELS:
        mine = table[deployed, panel]
        per_case = []
        for r in mine.values():
            node = {x["path"]: x for x in json.loads(r["switches"])}
            n = node[""]["calls"]
            assert n == int(r["events"]) == int(r["root_calls"]) and node["1"]["calls"] == n - node[""]["on"] \
                and node["11"]["calls"] == node["1"]["calls"] - node["1"]["on"]
            # c1 > 0 implies c2 > 0, and c2 > 0 implies c3 > 0: the four leaves behind an off branch are never reached
            unreachable = (node["0"]["calls"] - node["0"]["on"]) + (node["00"]["calls"] - node["00"]["on"]) \
                + node["01"]["calls"] + (node["10"]["calls"] - node["10"]["on"])
            per_case.append(dict(r, decisions=n, heavy=node[""]["on"] / n, moderate=node["1"]["on"] / n,
                                 light=node["11"]["on"] / n, idle=(node["11"]["calls"] - node["11"]["on"]) / n,
                                 unreachable=unreachable))
        scopes = [("all", None, None)] + [(f"{f}={v}", f, v) for f in ("size", "load", "relocation")
                                          for v in sorted({r[f] for r in per_case})]
        for label, f, v in scopes:
            part = [r for r in per_case if f is None or r[f] == v]
            if not part:
                continue
            regimes.append(dict(panel=panel, scope=label, cases=len(part), decisions=sum(r["decisions"] for r in part),
                                **{f"{k}_pct": 100 * mean(r[k] for r in part) for k in ("heavy", "moderate", "light", "idle")},
                                idle_decisions=sum(round(r["idle"] * r["decisions"]) for r in part),
                                unreachable_decisions=sum(r["unreachable"] for r in part)))
    write("twin-regimes.csv", regimes)


def main() -> None:
    deployed()
    curves()
    seed_means()
    mechanism()
    search()
    twins()


if __name__ == "__main__":
    main()
