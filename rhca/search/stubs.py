"""Offline responders for every language-model role of the study.

The responders draw from the typed design space at random. They exist to
exercise the complete pipeline without a network (tests, ``smoke --offline``):
every code path that a real answer can take is reached, including unusable
answers and their repair. Results obtained with them say nothing about a
language model and are never accepted where provider responses are required.
"""

from rhca.dsl.program import SEED, sites
from rhca.llm import StubClient
from rhca.search.space import cuts_from, random_edit, random_leaf, random_program

BAD_ANSWERS = 0.15  # share of first answers that cannot be used


def _programs(packet):
    """Programs that a request shows to the generator."""
    found = []
    for key in ("programs", "rules"):
        found += [item["program"] for item in packet.get(key, []) if isinstance(item, dict)]
    for key in ("program", "better_program", "worse_program", "seed_program"):
        if isinstance(packet.get(key), dict):
            found.append(packet[key])
    elite = packet.get("elite_rule")
    if isinstance(elite, dict):
        found.append(elite["program"])
    return found


def diagnosis(packet, rng):
    features = packet.get("evidence", {}).get("state_features", {})
    if features:
        name = max(features, key=lambda k: features[k]["ranges"][-1]["tardiness_share"])
        return {"hypothesis": f"Most tardiness accrues where {name} is high; change the leaf that acts there."}
    return {"hypothesis": "Change the dispatching priority of the leaf that acts most often."}


def design(packet, rng):
    incumbent = packet["incumbent"]["program"]
    donors = [item["program"] for item in packet.get("donors", [])]
    cuts = cuts_from(packet.get("evidence"))
    repairing = any("error" in slot for slot in packet["slots"])
    edits = []
    for slot in packet["slots"]:
        edit = random_edit(rng, slot, incumbent, donors, cuts)
        if not repairing and rng.random() < BAD_ANSWERS:
            edit["changes"] = {"dispatch": "atc + unknown_variable"}
        edits.append(edit)
    return {"edits": edits}


def program(packet, rng):
    """A complete program near one of the programs of the request."""
    shown = _programs(packet)
    if "error" not in packet and rng.random() < BAD_ANSWERS:
        return {"description": "unusable answer of the stub", "program": {"dispatch": "atc"}}
    base = next(leaf for _, leaf in sites(rng.choice(shown))) if shown else SEED
    made = random_program(rng, base) if rng.random() < 0.5 else random_leaf(rng, base)
    return {"description": "random program of the offline stub", "program": made}


def reflection(packet, rng):
    return {"reflection": rng.choice((
        "Prefer rules that react to late orders.",
        "Keep relocation rare when travel is long.",
        "Combine slack with remaining work in the priority.",
    ))}


def analysis(packet, rng):
    return {"strengths": "Uses projected tardiness to price layouts.",
            "weaknesses": "Ignores the queue length at the bottleneck stage.",
            "suggestions": rng.choice(("Add slack to the priority.", "Raise the migration margin."))}


def responders():
    table = {"diagnosis": diagnosis, "design": design, "repair": design,
             "reevo-generator": program, "reevo-reflector": reflection,
             "evodr-llm-a": program, "evodr-llm-s": analysis, "sampling": program}
    table.update({f"eoh-{name}": program for name in ("i1", "e1", "e2", "m1", "m2", "m3")})
    return table


def client(label="default"):
    return StubClient(responders(), label=label)
