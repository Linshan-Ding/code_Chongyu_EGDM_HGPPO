"""Train graph residual action values on counterfactual episode tardiness in minutes."""

import os
import random
import uuid
from copy import deepcopy
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
import torch.nn.functional as F
from filelock import FileLock

from agent.paper.flow_clearance import joint_action
from agent.paper.flow_graph import FlowActionValue
from agent.paper.policies import BetaView, Policy, dispatch_atc_after
from agent.paper.storage import json_digest, read_json
from environment.env import AssemblyEnv

from .protocol import immutable
from .simulation import (
    MinuteCandidates,
    avg_tardiness,
    configuration,
    file_hash,
    instance,
    measure,
    packed_read,
    packed_write,
    terminal,
)


def fork(env):
    return deepcopy(
        env, {id(x): x for x in (env.cfg, env.sim.instance, env.graph_builder)}
    )


def continuation_z(snapshot, moves, options):
    env = fork(snapshot)
    follow = Policy("Flow-ATC", options)
    follow.reset(env)
    action = dispatch_atc_after(BetaView(env), options["atc_k"], joint_action(moves))
    for _ in range(options["event_limit"]):
        state, _, done, info = env.step(action)
        if done:
            n = len(env.sim.instance.orders)
            z = avg_tardiness(terminal(state, n))
            if abs(z * n - info["twt"]) > 1e-5:
                raise ValueError("Counterfactual terminal tardiness mismatch")
            return z
        action = follow.act(env)
    raise ValueError("Graph training continuation did not terminate")


def collect(task):
    root, spec = task
    path = root / "graph" / "corpus" / (spec["instance_id"] + ".json.gz")
    if path.exists():
        saved = packed_read(path)
        if saved["case"] != spec:
            raise ValueError("Graph corpus instance changed")
        return str(path)
    options, cfg = configuration()
    case, _ = instance(spec)
    env = AssemblyEnv(cfg)
    env.reset(case)
    builder = MinuteCandidates(case)
    rng = random.Random(spec["seed"])
    reservoir, trace = [], []
    seen = 0
    for event in range(options["event_limit"]):
        view = BetaView(env)
        moves, ctx = builder.proposals(view)
        choice = 0
        if ctx is not None:
            seen += 1
            index = seen - 1 if seen <= 6 else rng.randrange(seen)
            if index < 6:
                rec = (event, fork(env), moves)
                if index < len(reservoir):
                    reservoir[index] = rec
                else:
                    reservoir.append(rec)
            if rng.random() < 0.25:
                choice = rng.randrange(1, len(moves))
        trace.append(choice)
        _, _, done, _ = env.step(
            dispatch_atc_after(view, options["atc_k"], joint_action(moves[choice]))
        )
        if done:
            break
    else:
        raise ValueError("Graph behavior trajectory did not finish")
    samples = [
        dict(event=i, moves=moves, z=[continuation_z(e, m, options) for m in moves])
        for i, e, moves in sorted(reservoir, key=lambda x: x[0])
    ]
    packed_write(
        path, dict(case=spec, trace=trace, samples=samples, opportunities=seen)
    )
    return str(path)


def observations(paths):
    options, cfg = configuration()
    result = []
    for path in paths:
        record = packed_read(Path(path))
        case, _ = instance(record["case"])
        env = AssemblyEnv(cfg)
        env.reset(case)
        builder = MinuteCandidates(case)
        wanted = {s["event"]: s for s in record["samples"]}
        for i, choice in enumerate(record["trace"]):
            view = BetaView(env)
            plans, ctx = builder.proposals(view)
            if i in wanted:
                sample = wanted[i]
                if json_digest(plans) != json_digest(sample["moves"]):
                    raise ValueError("Graph training action set changed")
                obs = builder.observe(view, plans, ctx, atc_k=options["atc_k"])
                target = torch.tensor(
                    [v - sample["z"][0] for v in sample["z"]], dtype=torch.float32
                )
                result.append((obs, target))
            _, _, done, _ = env.step(
                dispatch_atc_after(view, options["atc_k"], joint_action(plans[choice]))
            )
            if done != (i == len(record["trace"]) - 1):
                raise ValueError("Invalid graph training trajectory")
    if not result:
        raise ValueError("Graph development contained no decisions with alternatives")
    return result


def atomic_torch(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    try:
        torch.save(value, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def train(root, registry, pool):
    folder = root / "graph"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / "train.lock"), timeout=86400):
        if (folder / "complete.json").exists():
            data = read_json(folder / "complete.json")
            for entry in data.values():
                if (
                    file_hash(root / entry["model"]["checkpoint"])
                    != entry["model"]["sha256"]
                ):
                    raise ValueError("Saved graph model changed")
            return data
        start = perf_counter()
        specs = registry["panels"]["graph-train"]
        mapper = map if pool is None else pool.map
        paths = list(mapper(collect, [(root, s) for s in specs]))
        examples = observations(paths)
        immutable(
            folder / "corpus.json",
            dict(
                cases=[s["instance_id"] for s in specs],
                sampled_states=len(examples),
                hashes={Path(p).name: file_hash(p) for p in paths},
            ),
        )
        results = {}
        for seed in registry["seeds"]:
            results[str(seed)] = train_seed(root, registry, pool, examples, seed)
        immutable(folder / "complete.json", results)
        immutable(folder / "cost.json", {"wall_seconds": perf_counter() - start})
        return results


def train_seed(root, registry, pool, samples, seed):
    folder = root / "graph" / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "selected.json").is_file():
        return read_json(folder / "selected.json")
    options, _ = configuration()
    torch.manual_seed(seed)
    params = dict(edges=True, hidden=24, layers=2, visible_prior=True)
    model = FlowActionValue(options, samples[0][0].graph, **params)
    control = registry["graph"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=control["learning_rate"], weight_decay=0.0001
    )
    start_epoch = 1
    log = []
    validations = []
    stale = 0
    resume = folder / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        log, validations, stale = state["log"], state["validations"], state["stale"]
        start_epoch = state["epoch"] + 1
    for epoch in range(start_epoch, control["epochs"] + 1):
        if stale >= control["patience"]:
            break
        order = list(range(len(samples)))
        random.Random((seed << 16) + epoch).shuffle(order)
        model.train()
        loss_sum = 0.0
        for i in range(0, len(order), 32):
            batch = [samples[j] for j in order[i : i + 32]]
            optimizer.zero_grad(set_to_none=True)
            predictions = model([x for x, _ in batch])
            loss = torch.stack(
                [
                    F.smooth_l1_loss(p[1:], y[1:], beta=0.5)
                    for p, (_, y) in zip(predictions, batch, strict=True)
                ]
            ).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        log.append(dict(epoch=epoch, training_loss=loss_sum / len(samples)))
        if epoch % control["check_every"] == 0:
            ck = folder / f"epoch-{epoch:03}.pt"
            if not ck.is_file():
                atomic_torch(
                    ck,
                    dict(
                        format="flow-action-value-1",
                        model=params,
                        weights=model.state_dict(),
                        seed=seed,
                        epoch=epoch,
                        margin=0.0,
                        units="minutes_per_order",
                    ),
                )
            desc = dict(
                method="Graph-Residual",
                seed=seed,
                unit=True,
                checkpoint=ck.relative_to(root).as_posix(),
                sha256=file_hash(ck),
            )
            rows = measure(root, pool, [desc], registry["panels"]["tuning"])[
                json_digest(desc)
            ]
            value = mean(r["z"] for r in rows)
            stale = (
                0
                if not validations or value < min(v["z"] for v in validations) - 1e-8
                else stale + 1
            )
            validations.append(dict(epoch=epoch, z=value, model=desc))
            print(f"Graph seed {seed} epoch {epoch}: {value:.3f} min", flush=True)
        atomic_torch(
            resume,
            dict(
                epoch=epoch,
                weights=model.state_dict(),
                optimizer=optimizer.state_dict(),
                rng=torch.get_rng_state(),
                log=log,
                validations=validations,
                stale=stale,
            ),
        )
    best = min(validations, key=lambda e: (e["z"], e["epoch"]))
    return immutable(
        folder / "selected.json",
        dict(
            model=best["model"],
            best_epoch=best["epoch"],
            stopping="validation_plateau"
            if stale >= control["patience"]
            else "epoch_limit",
            history=log,
            validation=validations,
        ),
    )
