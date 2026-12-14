"""Cross-check downloaded panel outcomes against the original order-level witnesses."""
import argparse
import gzip
import json
import tarfile
from collections import Counter
from pathlib import Path

from pce_rework.archive import ARCHIVE, check
from pce_rework.panels import REPEATS
from pce_rework.study import checked_plan, collect, gate, require
from rhca.episode import mean_tardiness, witness_path
from rhca.util import file_hash, immutable, json_digest, read_json


def verify(home):
    plan, stamp = checked_plan(home)
    require(gate(home)["passed"], "Missing pilot approval")
    receipt = check(home)
    expected, requests = {}, set()
    totals = Counter()
    for phase in REPEATS:
        local = read_json(home / (phase + "-acceptance.json"))
        require(local["sha256"] == file_hash(home / (phase + "-results.tar.gz")), "Transferred file hash")
        ids = []
        for response in sorted((home / phase).glob("run-*/calls/*/response.json")):
            details = read_json(response)["receipt"]
            require(details["batch_id"] == plan["batch"]+"-"+phase and
                    (details["model"],details["reasoning_effort"],details["thinking"]) ==
                    ("deepseek-flash","high","enabled"), "Unexpected provider record")
            ids.append(details["request_id"])
        require(len(set(ids)) == len(ids) == local["calls"] and set(ids) == set(local["request_ids"])
                and requests.isdisjoint(ids), "Duplicate or missing model receipt")
        requests.update(ids)
        tables = collect(home, phase)
        if phase=="formal":
            require(read_json(home / "formal-verified.json") ==
                    {k:[json_digest(t) for t in v] for k,v in tables.items()}, "Different evaluated tables")
        for panel, group in tables.items():
            for i, table in enumerate(group):
                reference = i==0 and panel in ("pilot","holdout")
                root = Path("reference-cache" if reference else "evaluation-cache")
                totals["causality"] += 3*len(table["solvers"]) if panel in ("pilot","holdout") else 0
                for solver, outcome in table["solvers"].items():
                    for j, case in enumerate(table["cases"]):
                        cid = case["instance_id"]
                        key = witness_path(root,solver,cid).as_posix()
                        value = (solver,cid,case["orders"],outcome["z"][j],outcome["events"][j])
                        require(expected.setdefault(key,value)==value,"Conflicting results")
                        totals["replayed"] += 1
    count = len(expected)
    with tarfile.open(home / ARCHIVE, mode="r:") as package:
        for member in package:
            if member.name not in expected:
                require(member.name.startswith("design-cache/"), "Unregistered assessment")
                continue
            pid,cid,n,z,events = expected.pop(member.name)
            data = json.loads(gzip.decompress(package.extractfile(member).read()))
            row = data["row"]
            require((row["solver"],row["case"],len(data["orders"]),row["z"],row["events"])
                    == (pid,cid,n,z,events) and mean_tardiness(data["orders"]) == z,
                    f"Witness differs from results for {cid}")
            totals["orders_checked"] += n
    require(not expected,"Missing assessment records")
    return immutable(home / "COMPLETE.json",{"batch":home.name,"registration":stamp,
                    "designs":REPEATS,"model":"deepseek-flash","reasoning_effort":"high",
                    "unique_requests":len(requests),"unique_assessments":count,**totals,
                    "archive_sha256":receipt["sha256"],"verified":True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    print(verify(parser.parse_args().home))
