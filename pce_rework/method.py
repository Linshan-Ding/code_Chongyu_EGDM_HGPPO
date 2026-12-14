"""Paired search for a general leaf and a small conditional portfolio.

All comparisons used by selection are made on development and validation only.
The online policy is an ordinary, bounded tree in the original DSL.
"""
from rhca.dsl.canonical import canonical, complexity
from rhca.dsl.edits import BLOCKS, compile_leaf, compile_twins, decode_leaf
from rhca.dsl.program import SEED
from rhca.search.space import random_leaf

SIZES = ("S", "M", "L")
FOCI = ("general", *SIZES)
ROUNDS = 4
SLOTS = 4
CAP = 16384
PROMPT = """
You design one-step edits to a single scheduling leaf. Use the supplied development
measurements to diagnose one weakness, then return only a JSON object with an edits
array. Give exactly four distinct viable local edits, each of the form
{"slot":0,"operator":"local","changes":{"width":5,"pairs":true},"idea":"brief purpose"}.
Slots are numbered 0,1,2,3. Every edit starts afresh from parent. Set only fields to
replace. Use flat fields arrivals, starts, buffer (not inside projection). Use plain
expression strings. Do not add switches, target indices, or conditions. The offline
selector tests small portfolios separately. Do not put neighbors in generators.
Keep the use of observable data and the original DSL. Aim to improve average
tardiness on NEW cases, especially under changing mixes. The label focus only
guides the search, it will never be available online. Offer a conservative refinement,
a relocation change, a dispatch or look-ahead change, and a bold joint change.
Avoid equivalent rescalings and solutions that ignore queued work. All four
proposals must be independently useful. No prose outside the object.
"""


def anchors():
    """Factorial starting points from the public leaf, no fitted parent programs."""
    fields = decode_leaf(SEED)
    yield canonical(SEED)
    generators = ["forecast", "long_forecast", "short_forecast", "weighted_forecast", "visible", "urgent"]
    for width in (4, 8):
        for arrivals, buffer, price in (
            (0, 0.0, "z"),
            (0, 0.1, "z + 0.08 * flow"),
            (1, 0.1, "z + 0.12 * flow + 0.04 * travel"),
            (2, 0.25, "z + 0.05 * flow + 0.1 * bottle"),
        ):
            yield compile_leaf(dict(fields, generators=generators, width=width, pairs=True,
                                    starts=4, arrivals=arrivals, buffer=buffer, margin=0.01, layout=price))


def proposals(parent, reply):
    """Keep valid slots, accept echoed metadata only when consistent with its slot."""
    good, errors = {}, []
    items = reply.get("edits", [])
    if not isinstance(items, list):
        return {}, ["edits must be a list"]
    for item in items:
        try:
            if not isinstance(item, dict):
                raise ValueError("expected an edit")
            edit = dict(item)
            slot = edit.pop("slot", None)
            if type(slot) is not int or slot not in range(SLOTS) or slot in good:
                raise ValueError("bad or repeated slot")
            if edit.pop("operator", "local") != "local":
                raise ValueError("operator disagrees with the local slot")
            changes = edit.get("changes")
            if isinstance(changes, dict) and "projection" in changes:
                changes = dict(changes)
                projection = changes.pop("projection")
                if (not isinstance(projection, dict) or set(projection) - {"starts", "buffer", "arrivals"}
                        or changes.keys() & projection.keys()):
                    raise ValueError("bad or duplicate projection")
                edit["changes"] = changes | projection
            good[slot] = compile_twins(parent, edit, "local", conditional=False).u
        except (ValueError, TypeError, ArithmeticError, RecursionError, SyntaxError) as exc:
            errors.append(str(exc)[:150])
    return good, errors


def blocks(cases, rng):
    """A replication of every configuration in each screening block."""
    grouped = {}
    for case in cases:
        p = case["parameters"]
        key = (p["scale"], p["scenario"], p["load_ratio"], p["relocation_multiplier"])
        grouped.setdefault(key, []).append(case)
    if len(grouped) != 36 or {len(g) for g in grouped.values()} != {ROUNDS}:
        raise ValueError("Unexpected development panel")
    for group in grouped.values():
        rng.shuffle(group)
    return [[group[i] for group in grouped.values()] for i in range(ROUNDS)]


def subset(cases, size):
    return cases if size == "general" else [c for c in cases if c["parameters"]["scale"] == size]


def unique(ids):
    return list(dict.fromkeys(ids))


def pick(ids, score, n, specialists=True):
    """Include global leaders and each scale's leader, without duplicate slots."""
    overall = sorted(ids, key=lambda pid: (score(pid, "general"), pid))
    extra = [min(ids, key=lambda pid: (score(pid, s), pid)) for s in SIZES] if specialists else []
    return unique(overall[:max(1, n-len(extra))] + extra + overall)[:n]


def mix(ev, general, specialists):
    """Small fixed set of observable selectors. No use of scenario labels online."""
    root = ev.program(general)
    cond = {"S": "5 - stages", "M": "1 - abs(stages - 6)", "L": "stages - 7"}
    choices = {}

    def add(tree, sources):
        pid = ev.key(canonical(tree, max_leaves=3, max_depth=2))
        if pid != general:
            choices.setdefault(pid, unique([general, *sources]))

    def branch(test, pid, other):
        return {"switch": test, "then": ev.program(pid), "else": other}

    active = [s for s in SIZES if specialists[s] != general]
    for i, size in enumerate(active):
        pid = specialists[size]
        add(branch(cond[size], pid, root), [pid])
        for other in active[:i]:
            qid = specialists[other]
            add(branch(cond[size], pid, branch(cond[other], qid, root)), [pid, qid])
    if active:
        small, large = specialists["S"], specialists["L"]
        for condition, pid in (("backlog - 1.5 * stages", large), ("urgent - 0.6", large),
                               ("stages - backlog", small), ("concentration - 0.6", small)):
            if pid != general:
                add(branch(condition, pid, root), [pid])
        if general not in (small, large) and small != large:
            add(branch("backlog - 1.5 * stages", large, branch("stages - backlog", small, root)), [small, large])
    return choices


def accept(dev_difference, validation_difference, subgroup_losses):
    """Require a gain on both design panels and limit harm to any one scale."""
    return dev_difference < -0.015 and validation_difference < -0.03 and max(subgroup_losses) <= 0.25


def design(ctx):
    ev = ctx.evaluator
    dev, val = (ctx.cases[key] for key in ("development", "validation"))
    if set(ctx.cases) != {"development", "validation"} or len(val) != 36:
        raise ValueError("Only the two original design panels are permitted")
    screens = blocks(dev, ctx.rng("configuration blocks"))
    origin = {}
    rejected = []
    valid_edits = 0

    def enter(leaf, label):
        pid = ev.key(leaf)
        origin.setdefault(pid, label)
        return pid

    def run(ids, cases, relatives=None):
        ev.run([(pid, cases, (relatives or {}).get(pid, ())) for pid in ids])
        keep = [pid for pid in ids if ev.valid(pid, cases)]
        rejected.extend(pid for pid in ids if pid not in keep)
        return keep

    def scores(ids, cases):
        return {pid: {s: ev.mean(pid, subset(cases, s)) for s in FOCI} for pid in ids}

    def record(ids, cases):
        return {p: dict(program=ev.program(p), origin=origin[p], z=ev.values(p, cases)) for p in ids}

    def dev_score(pid, size):
        return ev.mean(pid, subset(dev, size))

    start = [enter(leaf, "anchor") for leaf in anchors()]
    seed = start[0]
    run([seed], val)
    ctx.note(seed)
    elites = run(start, dev)
    ctx.record("anchors", record(start, dev))
    print("anchors", len(elites), ctx.usage(), flush=True)
    for turn, screen in enumerate(screens):
        parents = [min(elites, key=lambda p: (dev_score(p, size), p)) for size in FOCI]
        leaders = pick(elites, dev_score, 5)
        board = scores(leaders, dev)
        advice = [{"leaf": ev.program(p), "minutes_by_scale": board[p]} for p in leaders]
        asks = []
        for size, parent in zip(FOCI, parents, strict=True):
            weak = {k: ev.mean(parent, [c for c in dev if c["parameters"]["scenario"] == k])
                    for k in ("D1", "D3", "D4")}
            packet = dict(focus=size, parent=ev.program(parent), by_scenario=weak,
                          leaders=advice, round=turn, slots=list(range(SLOTS)), operator="local")
            asks.append((f"r{turn}-{size}", "designer", PROMPT, packet, CAP))
        replies = ctx.ask_many(asks)
        if len(replies) != len(asks):
            raise RuntimeError("Incomplete design batch")
        pool = []
        diagnostics = []
        rng = ctx.rng(f"variation/{turn}")
        for idx, (reply, problem) in enumerate(replies):
            parent = ev.program(parents[idx])
            good, errors = proposals(parent, reply)
            diagnostics.append(dict(call=asks[idx][0], problem=problem, errors=errors, accepted=sorted(good)))
            valid_edits += len(good)
            for slot in sorted(good):
                pool.append(enter(good[slot], asks[idx][0] + "/" + str(slot)))
            donor = ev.program(rng.choice(leaders))
            block = rng.choice(tuple(BLOCKS))
            fields = decode_leaf(parent)
            fields.update({k: decode_leaf(donor)[k] for k in BLOCKS[block]})
            leaf = compile_leaf(fields)
            if leaf == parent or leaf == donor:
                leaf = random_leaf(rng, base=parent)
            pool.append(enter(leaf, "recombination-or-mutation"))
        candidates = [p for p in unique(pool) if p not in elites and p not in rejected]
        screened = run(candidates, screen)
        finalists = (pick(screened, lambda p, s: ev.mean(p, subset(screen, s)), 8)
                     if screened else [])
        passed = run(finalists, dev)
        elites = unique(elites + passed)
        ctx.record(f"round-{turn}", dict(parents=parents, proposals=diagnostics,
                   cases=[c["instance_id"] for c in screen], screening=record(candidates, screen),
                   finalists=record(finalists, dev), usage=ctx.usage()))
        print("round", turn, "screened", len(screened), "elites", len(elites), ctx.usage(), flush=True)
    if not valid_edits:
        raise RuntimeError("No admissible model proposals in this design")
    shortlist = unique([seed, *pick(elites, dev_score, 16)])
    audited = run(shortlist, val)

    def combined(pid, size="general"):
        return 0.5 * (dev_score(pid, size) + ev.mean(pid, subset(val, size)))

    def best(size):
        return min(audited, key=lambda p: (combined(p, size), complexity(ev.program(p))["expression_nodes"], p))

    single = best("general")
    ctx.note(single)
    specialists = {s: best(s) for s in SIZES}
    ctx.record("singles", dict(validation=record(shortlist, val), single=single, specialists=specialists))
    portfolios = mix(ev, single, specialists)
    eligible = [single]
    compared = {}
    for pid in run(list(portfolios), dev + val, portfolios):
        d = dev_score(pid, "general") - dev_score(single, "general")
        v = ev.mean(pid, val) - ev.mean(single, val)
        groups = [combined(pid, size) - combined(single, size) for size in SIZES]
        allowed = accept(d, v, groups)
        if allowed:
            eligible.append(pid)
        compared[pid] = dict(program=ev.program(pid), dev_delta=d, val_delta=v, scale_delta=groups,
                             accepted=allowed, z=ev.values(pid, dev + val))
    winner = min(eligible, key=lambda p: (combined(p) + 0.01 * complexity(ev.program(p))["switches"], p))
    ctx.record("portfolios", dict(winner=winner, options=compared, invalid=unique(rejected)))
    print("selected", complexity(ev.program(winner))["leaves"], "leaves", ctx.usage(), flush=True)
    return ctx.finish(winner, single_program_id=single, single_origin=origin[single],
                      candidates=ev.programs_evaluated(), invalid_candidates=len(set(rejected)),
                      valid_edits=valid_edits, tested_portfolios=len(portfolios),
                      admissible_portfolios=len(eligible)-1, stop="registered design completed")
