"""Trace conditional siblings and the selected deployment through the sealed run records."""

import json
import tarfile

from agent.paper.storage import json_digest


def _rounds(archive, method, reg, replay):
    paths = {
        f"variants/{method}/seed-{s}/r{n:02}/round.json": (s, n)
        for s in reg["seeds"]
        for n in range(1, reg["rounds"] + 1)
    }
    records = {}
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            key = paths.get(member.name.removeprefix("./"))
            if key is None:
                continue
            if key in records or not member.isfile():
                raise ValueError(f"Invalid archived round: {member.name}")
            with bundle.extractfile(member) as stream:
                record = json.load(stream)
            digest = record.pop("record_hash")
            if (
                record["status"] != "complete"
                or json_digest(record) != digest
                or (record["method"], record["seed"], record["generation"])
                != (method, *key)
            ):
                raise ValueError(
                    f"Archived round checksum or identity mismatch: {member.name}"
                )
            records[key] = record, digest
    if set(records) != set(paths.values()):
        raise ValueError("Incomplete manuscript method design chains")
    for seed in reg["seeds"]:
        previous = None
        for generation in range(1, reg["rounds"] + 1):
            record, digest = records[seed, generation]
            if record["previous_record_hash"] != previous:
                raise ValueError(f"Broken round chain: {method}/{seed}/{generation}")
            previous = digest
            yield record
        if previous != replay["chain_tips"][f"{method}/{seed}"]:
            raise ValueError(
                f"Round chain differs from the final replay: {method}/{seed}"
            )


def trace_guards(archive, method, reg, frozen, replay):
    if replay["registry"] != frozen["registry"]:
        raise ValueError("Design replay and freeze differ")
    solver = frozen["methods"][method]
    rows, origins = [], []
    for record in _rounds(archive, method, reg, replay):
        seed, generation = record["seed"], record["generation"]
        confirmation, promotion = record["confirmation"], record["promotion"]
        for h, u in confirmation["guard_controls"].items():
            score = confirmation["scores"][h]
            incumbent, control = score["versus_incumbent"], score["versus_u"]
            tested = promotion["scores"].get(h)
            row = {
                "design_seed": seed,
                "generation": generation,
                "h": h,
                "matched_u": u,
                "incumbent": promotion["previous_incumbent"],
                "pooled_h_minus_i_minutes": incumbent["pooled_delta_minutes"],
                "pooled_h_minus_u_minutes": control["pooled_delta_minutes"],
                "beats_incumbent": incumbent["passes"],
                "beats_matched_u": control["passes"],
                "confirmation_eligible": h in confirmation["eligible"],
                "promotion_nominated": tested is not None,
                "promotion_passed": tested["passes"] if tested else None,
                "promotion_winner": promotion["winner"],
                "retained_in_pool": h in record["pool"],
            }
            rows.append(row)
            if h == solver and row["retained_in_pool"]:
                for edit in record["edits"]:
                    if edit["versions"].get("h") == h and edit["versions"]["u"] == u:
                        origins.append(
                            dict(
                                **row,
                                operator=edit["operator"],
                                slot=edit["slot"],
                                archive_member=f"variants/{method}/seed-{seed}/r{generation:02}/round.json",
                                selection_h_minutes=frozen["scores"][h],
                                selection_u_minutes=frozen["scores"][u],
                            )
                        )
    if not origins:
        raise ValueError(
            "Frozen manuscript solver has no matching admitted conditional child"
        )
    relaxed = [r for r in rows if r["beats_incumbent"] and not r["beats_matched_u"]]
    return rows, {
        "method": method,
        "solver": solver,
        "rounds": len(reg["seeds"]) * reg["rounds"],
        "confirmed_h": len(rows),
        "better_than_incumbent": sum(r["beats_incumbent"] for r in rows),
        "better_than_both": sum(
            r["beats_incumbent"] and r["beats_matched_u"] for r in rows
        ),
        "better_than_incumbent_only": len(relaxed),
        "incumbent_only_round_winners": sum(
            r["promotion_winner"] == r["h"] for r in relaxed
        ),
        "deployment_origins": origins,
    }
