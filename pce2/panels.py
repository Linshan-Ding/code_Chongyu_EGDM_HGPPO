"""Independent pilot and blind-test cases, archived program identities and reference replays."""
import argparse
from pathlib import Path

from pce_rework.panels import (SOURCE, case_sets, check_service, frozen_programs, run_table)
from rhca.config import ROOT, raw
from rhca.dsl.canonical import program_id
from rhca.study import benchmark, protocol, verify
from rhca.util import file_hash, immutable, json_digest, read_json, seed_for

R1 = "rhca-redesign-r1-c566edca"
METHOD = "pce-r2"
REPS = {"pilot": 5, "formal": 10}
CONTROLS = {"pce-revised":10, "pce-random-cases":10, "eoh":10,
            "random-edits":10, "gphh-10x":5, "pce-single-agent":5}
ENDPOINTS = ("main", "d4", "generalisation")
SHARDS = 5


def panels(phase, version):
    n = {"pilot":1, "formal":2}[phase]
    namespace = "rhca-v2/adaptive/" + (version if phase=="pilot" else "reserved-final")
    due = benchmark.calibrated()["due_factor"]
    main = [benchmark.case_spec("main", *cfg, i, due_factor=due, namespace=namespace)
            for cfg in benchmark.configurations() for i in range(2*n)]
    extra = [benchmark.case_spec("stress", *cfg, i, due_factor=due, namespace=namespace)
             for cfg in benchmark.configurations(scenarios=["D4"]) for i in range(2*n)]
    shifted = []
    for old in benchmark.panel("generalisation"):
        for i in range(n):
            shifted.append(benchmark.case_spec(old["instance_id"].split("-")[0],
                           *benchmark.configuration_of(old), i, namespace=namespace,
                           due_factor=old["parameters"]["due_factor"]))
    return main + extra + shifted


def mask(cases, endpoint):
    if endpoint == "main":
        return [i for i,c in enumerate(cases) if c["part"]=="main"]
    if endpoint == "d4":
        return [i for i,c in enumerate(cases) if c["part"] in ("main","stress") and c["scenario"]=="D4"]
    if endpoint == "generalisation":
        return [i for i,c in enumerate(cases) if c["part"] in ("tight","unseen")]
    if endpoint in ("tight","unseen"):
        return [i for i,c in enumerate(cases) if c["part"]==endpoint]
    raise ValueError(endpoint)


def design_seed(phase, version, index):
    if index not in range(REPS[phase]):
        raise ValueError("Invalid design index")
    return seed_for(f"rhca-v2/adaptive/{version}/{phase}/design/{index}")


def references():
    previous = ROOT / "runs" / R1
    archive = ROOT / "runs" / SOURCE
    original = frozen_programs(archive)
    old = archive / "collected/runs/confirmatory"
    previous_ok = read_json(previous / "COMPLETE.json")
    if not previous_ok["verified"] or not read_json(previous/"formal-acceptance.json")["verified"]:
        raise ValueError("R1 not verified")
    rows = []
    for m, n in CONTROLS.items():
        for i in range(n):
            folder = previous / "formal" if m=="pce-revised" else old / "design" / m
            item = read_json(folder / f"run-{i:02d}" / "result.json")
            if item["method"] != m or item["status"]!="complete" or program_id(item["program"])!=item["program_id"]:
                raise ValueError("Incorrect reference identity")
            if m=="pce-revised" and json_digest(item) != read_json(folder / f"run-{i:02d}" / "verified.json")["result"]:
                raise ValueError("R1 identity mismatch")
            rows.append({k:item[k] for k in ("method","seed","program","program_id")} | {"index":i})
    return {"original":original["archive_sha256"], "revision":previous_ok["archive_sha256"], "rows":rows}


def register(home, version):
    protocol.require_lock()
    previous = {v["seed"] for name in benchmark.REGISTERED for v in benchmark.panel(name)}
    for phase in REPS:
        previous.update(v["seed"] for group in case_sets(phase,"r1").values() for v in group)
    new = [c["seed"] for phase in REPS for c in panels(phase, version)]
    if len(new)!=468 or len(set(new))!=len(new) or not previous.isdisjoint(new):
        raise ValueError("Case seed overlap")
    refs = immutable(home / "refs.json",references())
    return immutable(home / "plan.json",{
        "batch":home.name, "revision":version, "original_code":protocol.source_hash(),
        "panel_code":file_hash(ROOT/"pce2/panels.py"),
        "references":json_digest(refs),"budget":raw("study.yaml")["budget"],
        "designs":{phase:[design_seed(phase,version,i) for i in range(n)] for phase,n in REPS.items()},
        "panel_hashes":{phase:json_digest(panels(phase,version)) for phase in REPS},
        "endpoints":list(ENDPOINTS), "controls":CONTROLS,
        "gate":"All five completed with zero assessment failures and passed replay, model, budget, causality. On each endpoint, R2 mean strictly below the best of all six reference means and at least 3 of 5 individual designs below that best mean.",
        "testing":"Fresh 144 main, 96 D4 (48 shared with main), 120 shift. Two-sided exact rank sum on independent design means. Holm adjustment of all 18 comparisons. Two-level bootstrap 95% intervals crossed by seed and stratified cases. A strong superiority statement requires adjusted p<0.05 and a strictly negative upper bound vs the best mean for each endpoint.",
        "formal":"Only R2 gets ten new design runs. Frozen controls are re-scored. No formal panel access before a passing gate."})


def inputs(home, phase):
    protocol.require_lock()
    plan, ref = read_json(home/"plan.json"), read_json(home/"refs.json")
    specs = panels(phase,plan["revision"])
    if (plan["batch"]!=home.name or file_hash(ROOT/"pce2/panels.py")!=plan["panel_code"]
            or protocol.source_hash()!=plan["original_code"] or plan["references"]!=json_digest(ref)
            or json_digest(specs)!=plan["panel_hashes"][phase] or plan["controls"]!=CONTROLS):
        raise ValueError("Changed study")
    return plan, ref["rows"], specs


def reference_score(home, phase, shard, workers):
    if phase=="formal":
        from pce2.study import gate
        if not gate(home)["passed"]:
            raise ValueError("Blind panel blocked")
    _, rows, specs = inputs(home,phase)
    paths = home/"controls"/phase
    scoring = rows[shard::SHARDS]
    root = home/"references"
    data = run_table(root,phase,specs,scoring,workers)
    immutable(paths/f"{shard}.json",data)
    jobs, checks = [], []
    for info,row in zip(data["runs"],scoring,strict=True):
        block = data["solvers"][info["solver"]]
        if block["failed"]:
            raise ValueError("Reference assessment failed")
        desc = {"program":row["program"]}
        jobs.extend((str(root),s,desc,z) for s,z in zip(specs,block["z"],strict=True))
        checks.extend((desc, specs[i]) for i in (0, 2*len(specs)//4, -1))
    print("scored",phase,shard,len(jobs),flush=True)
    for f,tasks in ((verify._replay_episode,jobs),(verify._causal,checks)):
        issues = [v for v in verify._map(f,tasks,workers) if v]
        if issues:
            raise RuntimeError(str(issues[:2]))
    immutable(paths/f"{shard}-verified.json",{"sha256":json_digest(data),
              "schedules":len(jobs),"prefixes":len(checks),"errors":0})
    print("verified",phase,shard,len(jobs),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=("pilot","formal","service"))
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--shard",type=int,choices=range(SHARDS))
    cli.add_argument("--workers",type=int,default=1)
    args=cli.parse_args()
    if args.phase=="service":
        check_service(args.base)
    else:
        reference_score(args.base,args.phase,args.shard,args.workers)
