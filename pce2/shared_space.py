"""Reference action space for a prospective comparison, separate from sealed R2.

All selectors receive the same immutable menus at the same visible state.
The study fixes the replacement setting before running any of the selectors.
The historical results were NOT generated through this module.
"""

from dataclasses import dataclass
from itertools import combinations

from rhca.baselines.rules import _schedule_options
from rhca.dsl.shop import joint_action
from rhca.sim.masks import InvalidActionError, validate_composite_action


def proposals(state, masks, replacement):
    """Keep, relocate to unoccupied slots, or replace within a staffed idle cell."""
    yield ()
    if not masks.reconfigure_feasible:
        return
    singles = []
    for role, groups, resources in (
        ("worker", masks.worker, state.workers),
        ("robot", masks.robot, state.robots),
    ):
        idle = {g.resource_id for g in groups}
        for group in groups:
            rid = group.resource_id
            for dest in group.target_cells:
                if dest != resources[rid].configured_cell:
                    singles.append((role, rid, dest))
            if replacement:
                for cell in state.cells:
                    if cell.configured_worker is None or cell.configured_robot is None:
                        continue
                    old = getattr(cell, "configured_" + role)
                    if old in idle and old != rid:
                        # Preserve order! Release must precede filling the occupied slot.
                        yield ((role, old, -1), (role, rid, cell.cell_id))
    for move in singles:
        yield (move,)
    # A single may violate coverage on its own but be legal as part of a pair.
    for a, b in combinations(singles, 2):
        if a[:2] != b[:2]:
            yield (a, b)


@dataclass(frozen=True)
class SharedSpace:
    """Neutral, exhaustive reference within a fixed two-assignment grammar.

    Voluntary idling is disabled for everyone. A selector can rank or ignore an
    offered alternative, but cannot execute a private action outside the menu.
    """

    replacement: bool

    def layouts(self, env):
        legal = []
        for moves in proposals(env._last_state, env.candidates(), self.replacement):
            try:
                validate_composite_action(env.sim, joint_action(moves))
            except InvalidActionError:
                continue
            legal.append(moves)
        return tuple(legal)

    def decide(self, env, select_layout, select_start):
        """Selectors return an offered moves tuple or an offered ScheduleAssignment."""
        state = env._last_state
        menu = self.layouts(env)
        moves = select_layout(state, menu)
        if moves not in menu:
            raise ValueError("Layout outside common menu")
        action = joint_action(moves)
        prefix = ()
        while True:
            options = tuple(
                _schedule_options(
                    env,
                    reconfigure=action.reconfigure,
                    workers=action.worker_assignments,
                    robots=action.robot_assignments,
                    prefix=prefix,
                )
            )
            if not options:
                chosen = joint_action(moves, prefix)
                validate_composite_action(env.sim, chosen)
                return chosen
            selected = select_start(state, moves, prefix, options)
            if not any(selected == start for start, _ in options):
                raise ValueError("Start outside common menu")
            prefix += (selected,)
