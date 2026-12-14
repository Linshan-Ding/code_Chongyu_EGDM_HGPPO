"""One public scheduler with same-event replacement and voluntary waiting disabled."""

from pathlib import Path

from pce2.policy import Responsive
from rhca.util import json_digest, read_json

METHOD = "pce-no-replacement-no-wait"
DEPLOYMENT = Path(__file__).with_name("deployment.json")
FIXED = {"replace": False, "wait": 0.0}


def disabled(desc):
    """Apply both restrictions without changing the archived descriptor."""
    return desc | {"r2": desc["r2"] | FIXED}


def validate(settings):
    wait = settings.get("wait")
    if (
        settings.get("replace") is not False
        or type(wait) not in (float, int)
        or wait != 0
    ):
        raise ValueError("Resource replacement and voluntary waiting are disabled")


def load_policy(path):
    selected = read_json(path)
    desc = selected["policy"]
    if selected["method"] != METHOD or selected["solver"] != json_digest(desc):
        raise ValueError("Expected a verified deployment for the current method")
    validate(desc["r2"])
    return desc["r2"]


class MainPolicy(Responsive):
    """Use the frozen dispatch rule with both restrictions on every event."""

    def __init__(self, parameters=None):
        if parameters is None:
            parameters = load_policy(DEPLOYMENT)
        settings = FIXED | parameters
        validate(settings)
        super().__init__(settings)

    def act(self, env):
        validate(self.initial)
        action = super().act(env)
        if self.counters["deferred"]:
            raise RuntimeError("Unexpected voluntary waiting")
        if any(
            a.target_cell < 0
            for a in (*action.worker_assignments, *action.robot_assignments)
        ):
            raise RuntimeError("Unexpected detachment")
        return action
