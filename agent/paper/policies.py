"""Policy adapters for online scheduling on the shared event simulator."""
import hashlib
import random
from .resource_features import EventView, rule_config
from .flow_clearance import FlowClearancePolicy, joint_action
from agent.baselines.rules import FixedEDDPolicy, PeriodicATCPolicy, _RulePolicy, _dispatch
from agent.baselines.optimization import RollingHorizonMILPPolicy, OptimizationBaselineConfig
from agent.baselines.alns import RollingHorizonALNSPolicy, ALNSBaselineConfig
from environment.state import CompositeAction


class BetaView(EventView):
    dispatch_beta = 1.0


def dispatch_atc_after(view, atc_k, proposal):
    starts = _dispatch(view, rule="ATC", atc_k=atc_k, reconfigure=proposal.reconfigure,
                       workers=proposal.worker_assignments, robots=proposal.robot_assignments)
    return CompositeAction(proposal.reconfigure, proposal.worker_assignments, proposal.robot_assignments, starts)


class Policy:
    def __init__(self, name, options, seed=0):
        self.name, self.options, self.seed = name, options, seed
        rule = rule_config(options)
        if name == "RH-MILP":
            self.policy = RollingHorizonMILPPolicy(OptimizationBaselineConfig(
                rolling_time_limit_seconds=options["milp_seconds"], rolling_max_reconfiguration_moves=options["milp_moves"]), rule)
        elif name == "RH-ALNS":
            self.policy = RollingHorizonALNSPolicy(ALNSBaselineConfig(iterations_per_event=options["alns_iterations"],
                max_reconfiguration_moves=options["alns_moves"]), rule)
        elif name not in ("Opportunity-ATC", "Flow-Clearance", "Flow-ATC"):
            self.policy = (_RulePolicy(rule, "Fixed-ATC", "ATC") if name == "Fixed-ATC" else
                           {"Fixed-EDD": FixedEDDPolicy, "Periodic-ATC": PeriodicATCPolicy}[name](rule))

    def reset(self, env):
        if self.name in ("Flow-Clearance", "Flow-ATC"):
            self.policy = FlowClearancePolicy(env.sim.instance)
            return
        if hasattr(self, "policy"):
            self.policy.reset(env)
        if self.name == "RH-ALNS":
            data = f"{env.sim.instance.instance_id}:{self.seed}".encode()
            self.policy.rng = random.Random(int.from_bytes(hashlib.sha256(data).digest()[:8], "little"))

    def act(self, env):
        if self.name == "Flow-ATC":
            view = BetaView(env)
            if not view._last_state.orders:
                return CompositeAction.keep()
            moves, _ = self.policy.resource_action(view, self.policy.current_layout(view._last_state))
            return dispatch_atc_after(view, self.options["atc_k"], joint_action(moves))
        return self.policy.act(BetaView(env))
