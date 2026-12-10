#!/usr/bin/env python3
"""Replay conditional children and their unconditional twins on registered cases.

This script is bound to the code and data of the first study (v1): run it on commit 1dde96e (archive/v1/README.md).

Nothing is designed, tuned or selected here, and no language model is called. The script takes the conditional
children of PCE that beat the incumbent on the confirmation cases of their round but lost to their unconditional twin
there (group `worse` of `derived/eligible-h-vs-u.csv`), and it runs each child and its twin again on

  confirmation   the eight confirmation cases of the round that created the pair,
  selection      the 144 cases of the selection panel, on which the freeze chooses the deployed program,
  diagnostic     the 36 cases of the diagnostic panel, which no decision of the study uses.

The test and transfer panels are not touched. A replay must reproduce the released scores: the score of every
confirmation case (run records) and the selection mean of every program (`freeze.json`). The run then yields what the
released files do not hold: the score of each selection and diagnostic case, the statistics of each schedule, and how
often every switch of a program was reached and was on. The switch counts come from a counter around `Branch.act`
(`agent/design/programs.py`), which changes no decision.

The analysis was designed after the selection means of these programs were known, so it is exploratory. The script
reads `outputs/` and `reproducibility/` and writes only `paper_assets/derived/twin-replay.csv`. Rows already in that
file are kept, so an interrupted run resumes where it stopped.

Usage, from the repository root:
    python paper_assets/scripts/twin_replay.py --workers 4
    python paper_assets/scripts/twin_replay.py --panels confirmation                   # trial on the short cases
    python paper_assets/scripts/twin_replay.py --panels selection --sizes S --limit 4  # trial on a few cases
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))     # schedule_stats.run, also in the spawned workers
DERIVED = ROOT / "paper_assets" / "derived"
OUT = DERIVED / "twin-replay.csv"
RECORDS = ROOT / "reproducibility" / "pce-ablation-v1" / "pce-run-records.tar.gz"
METHOD = "pce-incumbent-only"
RUNS = {101: "A", 211: "B", 307: "C"}
PANELS = ("confirmation", "selection", "diagnostic")
SIZES = ("S", "M", "L")
EPS = 1e-8  # tolerance of agent/formal/protocol.py
FIELDS = ("pair", "role", "program", "panel", "case", "setting", "size", "scenario", "load", "relocation",
          "mean_tardiness", "recorded", "reproduced", "orders", "operations", "events", "reconfigurations", "moves",
          "moves_worker", "moves_robot", "moves_cross_stage", "unconfigured", "transit_minutes", "makespan", "resources",
          "busy_minutes", "ops_H", "ops_R", "ops_HR", "minutes_H", "minutes_R", "minutes_HR", "tardy_orders",
          "flow_time", "max_tardiness", "root_calls", "root_on", "switches")


def setup():
    """The pairs, their descriptors and cases, and the released scores that a replay must reproduce."""
    from reproducibility.paper import verified_inputs

    reg, frozen, _, _ = verified_inputs()
    with (DERIVED / "eligible-h-vs-u.csv").open(encoding="utf-8", newline="") as f:
        pairs = [r for r in csv.DictReader(f) if r["group"] == "worse"]
    programs, recorded = [], {}
    with tarfile.open(RECORDS, "r:gz") as tar:
        for r in pairs:
            seed, gen = int(r["design_seed"]), int(r["generation"])
            confirm = [c for phase in ("a", "b") for c in reg["panels"][f"{seed}/r{gen:02d}/{phase}"]]
            for role, key in (("h", r["h"]), ("u", r["matched_u"])):
                programs.append(dict(pair=f"{RUNS[seed]}/{gen}", role=role, key=key, desc=frozen["catalog"][key],
                                     confirmation=confirm))
            for phase in ("a", "b"):
                member = f"./variants/{METHOD}/seed-{seed}/r{gen:02d}/episodes/{phase}.json"
                rows = json.load(tar.extractfile(member))["rows"]
                for key in (r["h"], r["matched_u"]):
                    for e in rows[key]:
                        recorded[key, e["case"]] = float(e["z"])
    if len({p["key"] for p in programs}) != len(programs):
        raise ValueError("A program belongs to two pairs")
    for p in programs:
        if any((p["key"], c["instance_id"]) not in recorded for c in p["confirmation"]):
            raise ValueError(f"The run records hold no confirmation score for {p['pair']} {p['role']}")
    return reg, frozen, programs, recorded


def episode(task):
    """One episode of one program on one case, with the counts of its switches."""
    program, panel, spec = task
    from agent.design import programs as lang
    from schedule_stats import run

    if not getattr(lang.Branch, "_counted", False):     # count the decisions that reach each switch
        original = lang.Branch.act

        def act(self, env):
            self.calls = getattr(self, "calls", 0) + 1
            return original(self, env)

        lang.Branch.act, lang.Branch._counted = act, True

    def probe(policy, events):
        found = []

        def walk(node, path):                           # path: 0 is the branch taken when the switch is on, 1 otherwise
            if isinstance(node, lang.Branch):
                found.append(dict(path=path, switch=node.body.get("switch", ""), calls=getattr(node, "calls", 0),
                                  on=int(node.enabled)))
                for i, child in enumerate(node.children):
                    walk(child, path + str(i))

        walk(policy, "")
        if found and found[0]["calls"] != events:
            raise ValueError("The root switch was not reached at every decision")
        return dict(root_calls=found[0]["calls"] if found else "", root_on=found[0]["on"] if found else "",
                    switches=json.dumps(found, separators=(",", ":")))

    row = run(program["pair"], program["desc"], spec, probe)
    del row["method"], row["run"]
    return dict(pair=program["pair"], role=program["role"], program=program["key"], panel=panel, **row)


def load() -> list[dict]:
    if not OUT.exists():
        return []
    with OUT.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(rows: list[dict], order: dict) -> None:
    rows = sorted(rows, key=lambda r: (order[r["program"]], PANELS.index(r["panel"]), r["case"]))
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(OUT)


def fill(rows: list[dict], frozen: dict, recorded: dict, panels: dict) -> list[dict]:
    """Attach the released score and whether the replay reproduces it.

    A confirmation case is compared with its own score in the run records. A selection row carries the released
    selection mean of its program and is marked once all cases of the panel are on file. The diagnostic panel has
    no released scores for these programs.
    """
    by_program: dict[str, list[dict]] = {}
    for r in rows:
        r["recorded"], r["reproduced"] = "", ""
        if r["panel"] == "confirmation":
            ref = recorded[r["program"], r["case"]]
            r["recorded"], r["reproduced"] = repr(ref), str(int(abs(float(r["mean_tardiness"]) - ref) <= EPS))
        elif r["panel"] == "selection":
            by_program.setdefault(r["program"], []).append(r)
    for key, group in by_program.items():
        ref = float(frozen["scores"][key])
        complete = {r["case"] for r in group} == {c["instance_id"] for c in panels["selection"]}
        mean = sum(float(r["mean_tardiness"]) for r in group) / len(group)
        for r in group:
            r["recorded"] = repr(ref)
            r["reproduced"] = str(int(abs(mean - ref) <= EPS)) if complete else ""
    return rows


def report(rows: list[dict], programs: list[dict]) -> None:
    for p in programs:
        mine = [r for r in rows if r["program"] == p["key"]]
        parts = []
        for panel in PANELS:
            group = [r for r in mine if r["panel"] == panel]
            if not group:
                continue
            mean = sum(float(r["mean_tardiness"]) for r in group) / len(group)
            checked = [r for r in group if r["reproduced"] != ""]
            note = "" if panel == "diagnostic" else (
                f", reproduced {sum(r['reproduced'] == '1' for r in checked)}/{len(checked)}" if checked else ", incomplete")
            parts.append(f"{panel} {len(group)} cases mean {mean:.3f}{note}")
        print(f"  {p['pair']:>5} {p['role']} {p['key'][:8]}  " + "; ".join(parts), flush=True)
    bad = [r for r in rows if r["reproduced"] == "0"]
    print(f"{len(rows)} rows on file, not reproduced: {len(bad)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--panels", nargs="+", default=list(PANELS), choices=PANELS)
    ap.add_argument("--sizes", nargs="+", default=list(SIZES), choices=SIZES)
    ap.add_argument("--pairs", nargs="+", default=None, help="pairs to run, such as A/14; default: all")
    ap.add_argument("--limit", type=int, default=0, help="first N cases of each size and panel, for a trial run")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--minutes", type=float, default=0, help="stop after this many minutes; the next run resumes")
    args = ap.parse_args()

    reg, frozen, programs, recorded = setup()
    order = {p["key"]: i for i, p in enumerate(programs)}
    chosen = [p for p in programs if args.pairs is None or p["pair"] in args.pairs]
    rows = load()
    done = {(r["program"], r["case"]) for r in rows}
    tasks = []
    for size in SIZES:                                  # short cases first, so that the reproduction shows early
        if size not in args.sizes:
            continue
        for panel in PANELS:
            if panel not in args.panels:
                continue
            for p in chosen:
                cases = p["confirmation"] if panel == "confirmation" else reg["panels"][panel]
                of_size = [c for c in cases if c["size"] == size]
                for c in (of_size[:args.limit] if args.limit else of_size):
                    if (p["key"], c["instance_id"]) not in done:
                        tasks.append((p, panel, c))
    print(f"{len(rows)} rows on file, {len(tasks)} episodes to run with {args.workers} workers", flush=True)
    start, last = time.time(), time.time()
    if tasks:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for i, row in enumerate(pool.imap_unordered(episode, tasks, chunksize=1), 1):
                rows.append({k: str(v) for k, v in row.items()})
                if time.time() - last > 60 or i == len(tasks):
                    save(fill(rows, frozen, recorded, reg["panels"]), order)
                    last = time.time()
                    print(f"  {i}/{len(tasks)} episodes, {(time.time() - start) / 60:.1f} min", flush=True)
                if args.minutes and time.time() - start > 60 * args.minutes:
                    save(fill(rows, frozen, recorded, reg["panels"]), order)
                    print(f"  stopped after {i}/{len(tasks)} episodes; run again to resume", flush=True)
                    pool.terminate()
                    break
    rows = fill(rows, frozen, recorded, reg["panels"])
    save(rows, order)
    report(rows, programs)


if __name__ == "__main__":
    main()
