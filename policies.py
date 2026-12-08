"""Baselines receive PublicView only. They never receive RescueEnv or raw info."""
from __future__ import annotations

from collections import Counter

from contracts import Action, Goal, MoveOutcome, SurvivorStatus as S, TaskKind
from planner import known_terrain, plan_next_cell
from world import DIRS, DIAGONAL_BLOCK_RULE, chebyshev, manhattan

BASELINES = ('request-a', 'no-support', 'rule')


class RulePolicy:
    """Distance/debris heuristic; optionally request once or infer a slow follower.

    Baseline-specific memory contains only observed movement outcomes and cell
    visit counts. It is reset per episode and is not part of learned observations.
    """
    def __init__(self, mode='rule'):
        if mode not in BASELINES:
            raise ValueError(mode)
        self.mode = mode
        self.reset()

    def reset(self):
        self.attempts = [0, 0]
        self.failures = [0, 0]
        self.visits = Counter()
        self.previous_pos = None

    def act(self, view):
        if view.robot_pos != self.previous_pos:
            self.visits[view.robot_pos] += 1
            self.previous_pos = view.robot_pos
        for i, s in enumerate(view.survivors):
            if s.last_outcome != MoveOutcome.NO_CHANCE:
                self.attempts[i] += 1
                self.failures[i] += s.last_outcome == MoveOutcome.FAILED
        if view.task.kind == TaskKind.CROSS:
            return Action.CROSS
        if self.mode == 'request-a' and view.tick == 0:
            return Action.REQUEST_A
        active = [(i, s) for i, s in enumerate(view.survivors)
                  if s.status in (S.ACCOMPANYING, S.SUPPORTED, S.AWAITING_HANDOFF)]
        slow = [i for i, s in active if self.attempts[i] >= 4
                and self.failures[i] / self.attempts[i] >= .5]
        exit_dist = min(chebyshev(view.robot_pos, e) for e in view.exits)
        if self.mode == 'rule' and not view.support.requested:
            candidates = [(i, s) for i, s in active if s.status in (S.ACCOMPANYING, S.SUPPORTED)]
            if candidates and (slow or view.max_tick - view.tick < 70):
                chosen = next((i for i, _ in candidates if i in slow), candidates[0][0])
                return Action.REQUEST_A if chosen == 0 else Action.REQUEST_B

        supported = next((i for i, s in active if s.status == S.SUPPORTED), None)
        if supported is None and exit_dist > 2:
            for i, s in active:
                if i in slow and s.status == S.ACCOMPANYING:
                    if s.pos == view.robot_pos:
                        return Action.SUPPORT_A if i == 0 else Action.SUPPORT_B
                    return Action.WAIT  # let this follower catch up for assistance

        b = view.survivors[1]
        exit_index = min(range(len(view.exits)), key=lambda i: chebyshev(view.robot_pos, view.exits[i]))
        goal_action = Action(1 + exit_index)
        gp = view.exits[int(goal_action) - 1]
        if b.status == S.NOT_JOINED:
            # Rescue A first if the exit is substantially closer; otherwise find B.
            escort_a = view.survivors[0].status in (S.ACCOMPANYING, S.SUPPORTED)
            if not escort_a or exit_dist + 3 >= chebyshev(view.robot_pos, b.pos):
                goal_action, gp = Action.GOTO_B, b.pos
        if view.robot_pos == gp:
            return Action.WAIT  # survivors, not just the robot, must reach an exit
        exclusions = view.excluded_cells if int(view.goal) == int(goal_action) + 1 else ()
        nxt = plan_next_cell(view, gp, exclusions)
        walls, debris = known_terrain(view)

        def allowed(p):
            x, y = p
            return 0 <= x < view.grid_shape[1] and 0 <= y < view.grid_shape[0] and p not in walls

        def local_candidates():
            result = []
            rx, ry = view.robot_pos
            for dx, dy in DIRS:
                p = (rx + dx, ry + dy)
                if not allowed(p) or not view.terrain['visible'][dy + 1, dx + 1]:
                    continue
                a, b_wall = not allowed((rx + dx, ry)), not allowed((rx, ry + dy))
                if dx and dy and ((a or b_wall) if DIAGONAL_BLOCK_RULE == 'any' else (a and b_wall)):
                    continue
                result.append(p)
            return result

        if nxt is None or self.visits[nxt] >= 2:
            candidates = local_candidates()
            if candidates:
                # Exploration breaks local A* oscillation without giving it a map.
                nxt = min(candidates, key=lambda p: chebyshev(p, gp) + 3 * self.visits[p]
                          + (4 if debris.get(p, 0) == 3 else debris.get(p, 0)))
        if nxt is None:
            return Action.WAIT
        for _, s in active:
            if s.status in (S.ACCOMPANYING, S.AWAITING_HANDOFF) and s.pos is not None:
                if chebyshev(s.pos, nxt) > 2 and chebyshev(s.pos, nxt) > chebyshev(s.pos, view.robot_pos):
                    return Action.WAIT
        direction = (nxt[0] - view.robot_pos[0], nxt[1] - view.robot_pos[1])
        stage = debris.get(nxt, 0)
        if stage:
            if view.target_cell != nxt:
                return Action(3 + DIRS.index(direction))  # select even stage 3 directly
            orthogonal = manhattan(nxt, view.robot_pos) == 1
            # Removal benefits both followers. Stage 3 always needs removal.
            remove = orthogonal and (stage == 3 or (stage == 2 and len(active) >= 2))
            if remove:
                return Action.RELEASE if supported is not None else Action.REMOVE
            if stage < 3:
                return Action.CROSS
            return Action.DETOUR
        # Use GOTO when its proposed cell agrees, preserving the 3 goal actions.
        planned = plan_next_cell(view, gp, exclusions)
        if planned == nxt:
            return goal_action
        return Action(3 + DIRS.index(direction))
