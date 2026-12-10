"""Read-only access to the YAML configuration files."""

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


class ConfigNode:
    """Attribute access to a nested mapping."""

    def __init__(self, data):
        object.__setattr__(self, "_data", {k: self._wrap(v) for k, v in data.items()})

    @classmethod
    def _wrap(cls, value):
        if isinstance(value, dict):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(v) for v in value]
        return value

    @classmethod
    def _unwrap(cls, value):
        if isinstance(value, ConfigNode):
            return {k: cls._unwrap(v) for k, v in value._data.items()}
        if isinstance(value, list):
            return [cls._unwrap(v) for v in value]
        return value

    def __getattr__(self, name):
        try:
            return self._data[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        raise AttributeError("configuration is read-only")

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __contains__(self, key):
        return key in self._data

    def to_dict(self):
        return self._unwrap(self)

    def __repr__(self):
        return f"ConfigNode({self.to_dict()!r})"

    def __getstate__(self):
        return self.to_dict()

    def __setstate__(self, state):
        object.__setattr__(self, "_data", {k: self._wrap(v) for k, v in state.items()})


@lru_cache(maxsize=None)
def raw(name):
    """Parsed content of one file in ``configs/``."""
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf8"))


@lru_cache(maxsize=1)
def project():
    """Generator distributions (``cfg.instance``) and simulator switches (``cfg.env``)."""
    return ConfigNode(
        {"instance": raw("instance.yaml")["instance"], "env": raw("simulator.yaml")["env"]}
    )


@lru_cache(maxsize=1)
def options():
    """Default parameters of the rule baselines and the event limit of one episode."""
    return dict(raw("simulator.yaml")["options"])
