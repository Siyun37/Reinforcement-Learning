"""Robot A* using public terrain, optionally including previously observed walls.

Unknown cells cost 1. The returned adjacent cell is a suggestion, never an
instruction to cross/remove/detour. No persistent terrain map is maintained.
"""
from __future__ import annotations

import heapq

from contracts import PublicView, cell_entry_cost
from world import DIRS, DIAGONAL_BLOCK_RULE


def known_terrain(view: PublicView) -> tuple[set, dict]:
    walls, debris = set(), {}
    rx, ry = view.robot_pos
    for iy in range(3):
        for ix in range(3):
            if not view.terrain["visible"][iy, ix]:
                continue
            p = (rx + ix - 1, ry + iy - 1)
            if view.terrain["wall"][iy, ix]:
                walls.add(p)
            else:
                debris[p] = int(view.terrain["debris"][iy, ix])
    return walls, debris


def plan_next_cell(view: PublicView, goal_pos: tuple, excluded_cells, *, observed_walls=()) -> tuple | None:
    h, w = view.grid_shape
    start = tuple(view.robot_pos)
    if goal_pos is None:
        return None
    goal = tuple(goal_pos)
    walls, debris = known_terrain(view)
    walls.update(observed_walls)
    excluded = set(excluded_cells or ())

    def wall(p):
        return not (0 <= p[0] < w and 0 <= p[1] < h) or p in walls

    # An excluded goal is also blocked: a detour never silently re-enables it.
    if start == goal or wall(goal) or goal in excluded or debris.get(goal) == 3:
        return None

    def heuristic(p):
        return max(abs(p[0] - goal[0]), abs(p[1] - goal[1]))

    best, parent = {start: 0}, {start: None}
    queue, serial = [(heuristic(start), 0, 0, start)], 0
    while queue:
        _, cost, _, p = heapq.heappop(queue)
        if cost != best[p]:
            continue
        if p == goal:
            node = goal
            while parent[node] != start:
                node = parent[node]
            return node
        for dx, dy in DIRS:
            q = (p[0] + dx, p[1] + dy)
            if wall(q) or q in excluded:
                continue
            if dx and dy:
                a, b = wall((p[0] + dx, p[1])), wall((p[0], p[1] + dy))
                if (a or b) if DIAGONAL_BLOCK_RULE == "any" else (a and b):
                    continue
            entry = cell_entry_cost(debris.get(q, 0))
            if entry is None:
                continue
            new_cost = cost + entry
            if new_cost < best.get(q, float("inf")):
                best[q], parent[q] = new_cost, p
                serial += 1
                heapq.heappush(queue, (new_cost + heuristic(q), new_cost, serial, q))
    return None
