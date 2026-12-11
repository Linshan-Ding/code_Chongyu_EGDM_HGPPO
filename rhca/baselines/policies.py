"""Named rule baselines behind one construction interface."""

import hashlib
import random

from rhca.baselines.alns import ALNSBaselineConfig, RollingHorizonALNSPolicy
from rhca.baselines.optimization import OptimizationBaselineConfig, RollingHorizonMILPPolicy
from rhca.baselines.rules import FixedEDDPolicy, PeriodicATCPolicy, _RulePolicy, dispatch_atc_after
from rhca.baselines.view import BetaView, rule_config
from rhca.dsl.shop import ShopModel, joint_action

RULES = ("Fixed-ATC", "Fixed-EDD", "Periodic-ATC", "Urgent-ATC", "RH-ALNS", "RH-MILP")


class UrgentATC:
    """Move resources towards due-date-weighted stage workload at every event, dispatch by ATC."""

    def __init__(self, options):
        self.options = options

    def reset(self, env):
        self.shop = ShopModel(env.sim.instance)

    def act(self, env):
        view = BetaView(env)
        state = view._last_state
        moves = ()
        if state.orders and view.candidates().reconfigure_feasible:
            moves, _ = self.shop.resource_action(
                view,
                self.shop.current_layout(state),
                load=self.shop.urgent_work(state),
            )
        return dispatch_atc_after(view, self.options["atc_k"], joint_action(moves))


class Policy:
    """A rule baseline by name. ``seed`` matters only for RH-ALNS."""

    def __init__(self, name, options, seed=0):
        if name not in RULES:
            raise ValueError(f"Unknown rule baseline: {name}")
        self.name, self.options, self.seed = name, options, seed
        rule = rule_config(options)
        if name == "Urgent-ATC":
            self.policy = UrgentATC(options)
        elif name == "RH-MILP":
            self.policy = RollingHorizonMILPPolicy(
                OptimizationBaselineConfig(
                    rolling_time_limit_seconds=options["milp_seconds"],
                    rolling_max_reconfiguration_moves=options["milp_moves"],
                ),
                rule,
            )
        elif name == "RH-ALNS":
            self.policy = RollingHorizonALNSPolicy(
                ALNSBaselineConfig(
                    iterations_per_event=options["alns_iterations"],
                    max_reconfiguration_moves=options["alns_moves"],
                ),
                rule,
            )
        elif name == "Fixed-ATC":
            self.policy = _RulePolicy(rule, "Fixed-ATC", "ATC")
        else:
            self.policy = {"Fixed-EDD": FixedEDDPolicy, "Periodic-ATC": PeriodicATCPolicy}[name](rule)

    def reset(self, env):
        self.policy.reset(env)
        if self.name == "RH-ALNS":
            data = f"{env.sim.instance.instance_id}:{self.seed}".encode()
            self.policy.rng = random.Random(
                int.from_bytes(hashlib.sha256(data).digest()[:8], "little")
            )

    def act(self, env):
        if self.name == "Urgent-ATC":
            return self.policy.act(env)
        return self.policy.act(BetaView(env))
