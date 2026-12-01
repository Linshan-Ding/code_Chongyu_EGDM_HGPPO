"""Physical simulator and online-policy configuration."""

from pathlib import Path

import yaml

from configs.config import ConfigNode, ProjectConfig, load_config

ROOT = Path(__file__).resolve().parents[2]


def settings():
    return yaml.safe_load((ROOT / "configs/scheduling.yaml").read_text(encoding="utf8"))


def project_config(options):
    cfg = load_config(
        [
            ROOT / "configs" / name
            for name in ("instance.yaml", "env.yaml", "algo.yaml", "curriculum.yaml")
        ]
    ).to_dict()
    cfg["algo"].update(
        gamma=1.0, embed_dim=options["hidden"], hgt_layers=options["layers"]
    )
    cfg["env"]["graph"].update(
        drop_completed=True,
        sparse_competition=True,
        continuous_normalization="signed_log1p",
        transit_features=bool(options.get("transit_aware_features", False)),
    )
    cfg["env"]["reward"].update(
        optional_potential_shaping=False,
        potential_eta=options["potential_eta"],
        potential_mode=options.get("potential_mode", "legacy"),
    )
    return ProjectConfig(**{k: ConfigNode(v) for k, v in cfg.items()})
