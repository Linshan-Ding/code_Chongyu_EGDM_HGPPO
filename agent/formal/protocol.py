"""Independent formal panels and immutable scientific settings."""

import hashlib
import itertools
import math
from pathlib import Path

from filelock import FileLock

from agent.paper.storage import read_json, write_json

PROJECT = Path(__file__).resolve().parents[2]
STUDY = "formal-tardiness-20261126-v1"
REGISTERED_PRIMARY = "always"
PRIMARY = REGISTERED_PRIMARY  # Historical result schemas and callers use this name.
GENERATIVE = ("always", "adaptive", "random-workflow", "fixed-pooled", "eoh", "evodr")
RULES = ("Periodic-ATC", "Urgent-ATC", "RH-MILP", "RH-ALNS")
METHODS = (*GENERATIVE, "Graph-Residual", *RULES)
PCE_PROFILE = "pce-ablation"
PCE_STUDY = "pce-ablation-v1"
PCE_ARMS = ("fixed-pooled", "pce-incumbent-only", "pce-u-only")
PCE_HISTORICAL = ("always", "eoh", "evodr", "Graph-Residual", *RULES)
PCE_CONTRASTS = ((PCE_ARMS[0], PCE_ARMS[1]), (PCE_ARMS[1], PCE_ARMS[2]))
LABELS = {
    "always": "GPT 外层始终改写 + DeepSeek",
    "adaptive": "条件启用 GPT 改写",
    "random-workflow": "同预算随机流程",
    "fixed-pooled": "固定流程、合并复验",
    "eoh": "EoH",
    "evodr": "EvoDR",
}
SIZES = {
    "S": (4, 7, 5, 4, 35, 3),
    "M": (6, 12, 8, 7, 80, 5),
    "L": (8, 18, 12, 10, 160, 8),
}
EPS = 1e-8
ONLINE_SEEDS = (457, 631, 829)
PHASES = {"discovery": 4, "a": 4, "b": 4, "promotion": 2}
LIMIT = {
    "calls": 3,
    "output_tokens": 17800,
    "candidate_episodes": 64,
    "promotion_episodes": 6,
}


def immutable(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path.parent / ".immutable.lock"), timeout=120):
        if path.exists():
            if read_json(path) != value:
                raise ValueError(f"Immutable experiment record changed: {path}")
        else:
            write_json(path, value)
    return value


def seed_for(label):
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "big")


def source_hashes():
    files = [
        f
        for name in ("agent", "configs", "data", "environment", "scripts", "vendor")
        for f in (PROJECT / name).rglob("*")
        if f.suffix in {".py", ".yaml"}
        and f != PROJECT / "agent" / "formal" / "publication.py"
    ]
    return {
        f.relative_to(PROJECT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(files)
    }


def settings_grid(smoke):
    if smoke:
        return {
            "Periodic-ATC": [{"period_minutes": 10.0, "atc_k": 2.0}],
            "Urgent-ATC": [{"atc_k": 2.0}],
            "RH-MILP": [{"milp_seconds": 0.2, "milp_moves": 3}],
            "RH-ALNS": [{"alns_iterations": 8, "alns_moves": 2}],
        }
    return {
        "Periodic-ATC": [
            dict(period_minutes=t, atc_k=k)
            for t, k in itertools.product((5.0, 10.0, 20.0), (1.0, 2.0, 4.0))
        ],
        "Urgent-ATC": [dict(atc_k=k) for k in (0.5, 1.0, 2.0, 4.0)],
        "RH-MILP": [
            dict(milp_seconds=t, milp_moves=m)
            for t, m in itertools.product((0.1, 0.2, 0.4), (1, 3))
        ],
        "RH-ALNS": [
            dict(alns_iterations=n, alns_moves=m)
            for n, m in itertools.product((20, 40, 80), (2, 4))
        ],
    }


def register(root, profile):
    smoke = profile == "smoke"
    if profile not in ("smoke", "formal"):
        raise ValueError("Unknown experimental profile")
    version = STUDY + "-" + profile
    seeds = [101] if smoke else [101, 211, 307]
    rounds = 1 if smoke else 30
    cells = list(itertools.product(SIZES, ("D1", "D3", "D4"), (0.65, 0.95), (0.5, 2.0)))
    # Interleave equipment sizes, then cycle through the 12 physical settings.
    cells.sort(key=lambda c: (c[1], c[2], c[3], tuple(SIZES).index(c[0])))
    used = set()
    panels = {}

    def case(split, cell_index, number, orders=None):
        size, scenario, load, move = cells[cell_index % len(cells)]
        s, m, h, r, j, v = SIZES[size]
        if smoke and split != "scale-check":
            s, m, h, r, j, v = (2, 4, 3, 2, 4, 2)
        elif orders is not None:
            j = orders
        cell = f"{size}-{scenario}-{round(load * 100)}-{round(move * 100)}"
        label = f"{version}/{split}/{cell}/{number}"
        rng = seed_for(label)
        while rng in used:
            rng = (rng + 1) % 2**32
        used.add(rng)
        return {
            "instance_id": f"{'sm' if smoke else 'ft'}-{split.replace('/', '-')}-{number:03}-{cell}",
            "cell": cell,
            "size": size,
            "split": split,
            "seed": rng,
            "parameters": {
                "scale": size,
                "scenario": scenario,
                "load_ratio": load,
                "relocation_multiplier": move,
                "due_tightness": "medium",
                "worker_skill_density": 0.75,
                "robot_capability_density": 0.65,
                "instance_parameters": dict(S=s, M=m, H=h, R=r, J=j, V=v),
            },
        }

    def make(split, indices, orders=None):
        indices = list(indices)
        panels[split] = [
            case(split, i, k, orders(k, cells[i % len(cells)][0]) if orders else None)
            for k, i in enumerate(indices)
        ]

    for seed in seeds:
        for gen in range(1, rounds + 1):
            for phase_index, phase in enumerate(("discovery", "a", "b", "promotion")):
                start = (gen - 1) * 5 + phase_index * 11 + seeds.index(seed) * 9
                count = 2 if phase == "promotion" else 4
                indices = [(start + q * 7) % 36 for q in range(count)]
                short = (
                    None
                    if phase == "promotion"
                    else lambda k, size: {"S": 8, "M": 16, "L": 24}[size]
                )
                make(f"{seed}/r{gen:02}/{phase}", indices, short)
    all_cells = range(3) if smoke else range(36)
    for name, reps in (
        ("tuning", 1),
        ("diagnostic", 1),
        ("selection", 1 if smoke else 4),
        ("blind", 1 if smoke else 8),
    ):
        make(name, [i for _ in range(reps) for i in all_cells])
    make(
        "graph-train",
        [i for _ in range(1 if smoke else 3) for i in all_cells],
        lambda k, s: {"S": 12, "M": 24, "L": 32}[s],
    )
    if smoke:
        make("transfer", [1, 2])
        make("scale-check", [0, 1, 2])
    else:
        make(
            "transfer",
            [i for _ in range(2) for i, c in enumerate(cells) if c[0] in ("M", "L")],
            lambda k, s: 50 if s == "M" else 100,
        )
    meta = dict(
        study=version,
        profile=profile,
        objective="case_equal_mean_unweighted_tardiness_minutes",
        methods=list(METHODS),
        primary=PRIMARY,
        seeds=seeds,
        online_seeds=list(ONLINE_SEEDS),
        rounds=rounds,
        budgets=dict(LIMIT),
        models=dict(
            outer="gpt-6.2-sol",
            outer_effort="max",
            outer_access="ChatGPT plan",
            inner="deepseek-flash",
            inner_effort="high",
            thinking="enabled",
        ),
        graph=dict(
            epochs=5 if smoke else 120, check_every=5, patience=8, learning_rate=0.001
        ),
        grid=settings_grid(smoke),
        panels=panels,
    )
    if not smoke:
        assert [len(panels[n]) for n in ("selection", "blind", "transfer")] == [
            144,
            288,
            48,
        ]
    assert len(used) == sum(map(len, panels.values()))
    return immutable(root / "registry.json", meta)


def avg_tardiness(orders):
    if not orders or len({o[0] for o in orders}) != len(orders):
        raise ValueError("Expected one completion per order")
    values = []
    for _, due, completion, tardy in orders:
        actual = max(0.0, completion - due)
        if (
            not all(map(math.isfinite, (due, completion, tardy)))
            or abs(actual - tardy) > EPS
        ):
            raise ValueError("Inconsistent per-order tardiness")
        values.append(actual)
    return math.fsum(values) / len(values)
