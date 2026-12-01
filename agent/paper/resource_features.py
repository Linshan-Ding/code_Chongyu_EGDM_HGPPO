"""A decision-epoch view and common ATC resource settings."""

from agent.baselines.base import RuleBaselineConfig


class EventView:
    """Cache read-only graph/masks for one physical state, never across events."""

    def __init__(self, env):
        self.env = env
        self._graph = self._candidates = None

    def __getattr__(self, key):
        return getattr(self.env, key)

    def graph(self):
        if self._graph is None:
            self._graph = self.env.graph()
        return self._graph

    def candidates(self):
        if self._candidates is None:
            self._candidates = self.env.candidates()
        return self._candidates


def rule_config(options):
    return RuleBaselineConfig(
        periodic_interval_minutes=options["period_minutes"],
        atc_k=options["atc_k"],
        relocation_time_penalty=options["travel_penalty"],
        max_reconfiguration_moves=options["max_moves"],
    )
