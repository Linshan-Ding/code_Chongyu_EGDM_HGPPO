"""Registry of the case panels that exist before the protocol lock.

``configs/panels.json`` lists every case of the development, validation,
tuning, pilot, generalisation and tiny panels with the hash of its generated
data. The registry is committed, so a change of the generator, of a
dependency or of the platform that alters a single instance is detected
(``python -m rhca.cli panels --check``). The confirmatory panel is not
registered: its seeds come from the protocol lock.
"""


from rhca.config import CONFIGS
from rhca.episode import instance
from rhca.study.benchmark import REGISTERED, design_digest, panel
from rhca.util import json_digest, process_pool, read_json, write_json

PATH = CONFIGS / "panels.json"


def _entry(spec):
    case, fingerprint = instance(spec)
    return {"instance_id": spec["instance_id"], "seed": spec["seed"],
            "orders": len(case.orders), "spec_sha256": json_digest(spec), "data_sha256": fingerprint}


def build(workers=1):
    """Generate every registered case and return the registry."""
    panels = {}
    with process_pool(workers) as pool:
        for name in REGISTERED:
            panels[name] = list(pool.map(_entry, panel(name), chunksize=8))
    ids = [entry["instance_id"] for entries in panels.values() for entry in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("case names are not unique across panels")
    return {"design_sha256": design_digest(), "panels": panels,
            "cases": {name: len(entries) for name, entries in panels.items()}}


def save(workers=1):
    registry = build(workers)
    write_json(PATH, registry)
    return registry


def check(workers=1):
    """Raise ``ValueError`` if a registered case no longer generates the same data."""
    stored, current = read_json(PATH), build(workers)
    if stored == current:
        return stored
    for name in REGISTERED:
        old = {e["instance_id"]: e for e in stored["panels"].get(name, [])}
        new = {e["instance_id"]: e for e in current["panels"][name]}
        changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        if changed:
            raise ValueError(f"panel {name}: {len(changed)} cases differ from configs/panels.json, "
                             f"first {changed[0]}")
    raise ValueError("configs/panels.json does not match the benchmark design")
