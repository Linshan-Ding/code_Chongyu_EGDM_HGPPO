"""A read-only view of the environment at one decision epoch."""

from rhca.baselines.base import RuleBaselineConfig


class EventView:
    """Cache feasibility masks and stage statistics for one physical state.

    A view must not be kept across events. ``dispatch_beta`` selects the slack
    used by ATC dispatch: 0 ignores the remaining route, 1 subtracts its minimum
    work content.
    """

    dispatch_beta = 0.0

    def __init__(self, env):
        self.env = env
        self._ratios = self._candidates = None
        self._moved_layouts = [None, {}]  # current layout and validated moves of this event

    def __getattr__(self, key):
        return getattr(self.env, key)

    def stage_load_ratios(self):
        if self._ratios is None:
            self._ratios = self.env.stage_load_ratios()
        return self._ratios

    def candidates(self):
        if self._candidates is None:
            self._candidates = self.env.candidates()
        return self._candidates


class BetaView(EventView):
    dispatch_beta = 1.0


def rule_config(options):
    return RuleBaselineConfig(
        periodic_interval_minutes=options["period_minutes"],
        atc_k=options["atc_k"],
        relocation_time_penalty=options["travel_penalty"],
        max_reconfiguration_moves=options["max_moves"],
    )
