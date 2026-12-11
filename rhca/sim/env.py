"""Reset/step wrapper around the event simulator.

One step validates a composite action (resource moves and operation starts),
applies it and advances the clock to the next decision event. The returned
state exposes only released orders.
"""

from __future__ import annotations

from rhca.problem.schema import AssemblyInstance
from rhca.sim.masks import (
    InvalidActionError,
    build_action_candidates,
    validate_composite_action,
)
from rhca.sim.simulator import AssemblySimulator, SimulatorError
from rhca.sim.stage_stats import stage_load_ratios
from rhca.sim.state import ActionCandidates, CompositeAction, DecisionState


class DeadlockError(SimulatorError):
    pass


class AssemblyEnv:
    def __init__(self, cfg, *, minimum_dwell_time: float | None = None) -> None:
        self.cfg = cfg
        self.sim = AssemblySimulator(cfg, minimum_dwell_time=minimum_dwell_time)
        self._last_state: DecisionState | None = None

    def reset(self, instance: AssemblyInstance) -> DecisionState:
        state = self.sim.reset(instance)
        self._last_state = state
        return state

    def candidates(self) -> ActionCandidates:
        if self.sim.instance is None:
            raise RuntimeError("call reset() before candidates()")
        return build_action_candidates(self.sim)

    def stage_load_ratios(self) -> list[float]:
        """Remaining visible work per serviceable cell, by stage."""
        if self.sim.instance is None:
            raise RuntimeError("call reset() before stage_load_ratios()")
        return stage_load_ratios(self.sim)

    def step(self, action: CompositeAction):
        if self.sim.instance is None:
            raise RuntimeError("call reset() before step()")
        if self.sim.is_done:
            raise RuntimeError("episode is already done")

        plan = validate_composite_action(self.sim, action)
        self.sim.apply_validated_action(plan)

        # Nothing was started or moved and no external event remains: the
        # episode is physically deadlocked, not finished.
        if not self.sim.is_done and len(self.sim.events) == 0:
            raise DeadlockError(
                "unfinished work remains, no processing/relocation is active, "
                "and no future arrival exists"
            )

        advance = self.sim.advance()
        done = self.sim.is_done
        state = self.sim.snapshot()
        self._last_state = state
        reward = float(advance.base_reward)
        info = {
            "delta_t": float(advance.delta_t),
            "twt": self.sim.twt() if done else None,
            "reward_twt": reward,
            "reconfiguration_count": int(self.sim.reconfiguration_count),
            "decision_event_types": tuple(t.value for t in advance.event_types),
        }
        return state, reward, done, info


__all__ = ["AssemblyEnv", "CompositeAction", "DeadlockError", "InvalidActionError"]
