"""Design methods of the study and their registered settings (configs/study.yaml)."""

from copy import deepcopy

from rhca.config import raw

ROLES = ("primary", "ablation", "baseline", "supplementary")


def algorithms():
    """Entry points by algorithm name; each takes a ``Run`` and returns its result record."""
    from rhca.search import eoh, evodr, gphh, pce, reevo, sampling

    return {"pce": pce.run, "eoh": eoh.run, "reevo": reevo.run, "evodr": evodr.run,
            "sampling": sampling.run, "gphh": gphh.run}


def _merge(base, override):
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def method(name, study=None):
    """The resolved entry of a method.

    Returns a dictionary with ``algorithm``, ``role``, ``label``, ``uses_llm``,
    ``settings``, ``budget`` (the limits of one design run) and ``llm``
    (changed provider fields, usually empty).
    """
    study = study or raw("study.yaml")
    table = study["methods"]
    if name not in table:
        raise KeyError(f"unknown method {name!r}; known: {', '.join(table)}")
    chain, seen = [], set()
    while name is not None:
        if name in seen:
            raise ValueError("cyclic method inheritance")
        seen.add(name)
        chain.append(table[name])
        name = table[name].get("base")
    entry = {}
    for item in reversed(chain):
        entry = _merge(entry, {k: v for k, v in item.items() if k != "base"})
    if entry.get("algorithm") not in algorithms() or entry.get("role") not in ROLES:
        raise ValueError("a method needs a known algorithm and role")
    entry.setdefault("uses_llm", True)
    entry.setdefault("llm", {})
    budget = dict(study["budget"])
    for key, factor in entry.pop("budget_factor", {}).items():
        budget[key] = int(budget[key] * factor)
    if not entry["uses_llm"]:
        budget.update(calls=0, output_tokens=0)
    entry["budget"] = budget
    return entry


def methods(study=None):
    """Names of all registered methods, in the order of the configuration."""
    return list((study or raw("study.yaml"))["methods"])
