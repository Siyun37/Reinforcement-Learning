"""
fallbacks.py - ③의 planner.py / observations.py가 생기기 전까지 쓰는 임시 구현 (담당: ②)

env.py는 planner.plan_next_cell, observations.encode_observation을 먼저 찾고,
없을 때만 이 파일을 쓴다. ③의 구현이 들어오면 이 파일은 지워도 된다.

두 함수 모두 PublicView만 사용한다 (숨겨진 정보 사용 금지).
"""
from __future__ import annotations

import heapq
from typing import Optional

import numpy as np

from contracts import (
    OBS_DTYPE, Goal, MoveOutcome, PublicView, SurvivorStatus, TaskKind, cell_entry_cost,
)
from world import DIRS, DIAGONAL_BLOCK_RULE


# ---------------------------------------------------------------------------
# 임시 A*: 현재 3×3 관측 + 우회 목록만 사용. 안 본 칸은 통행 가능, 추가 비용 없음
# ---------------------------------------------------------------------------
def _known_map(view: PublicView):
    """3×3에서 보이는 벽·잔해 단계를 {좌표: 값}으로."""
    rx, ry = view.robot_pos
    t = view.terrain
    walls, debris = set(), {}
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            i, j = dy + 1, dx + 1
            if not t["visible"][i, j]:
                continue
            p = (rx + dx, ry + dy)
            if t["wall"][i, j]:
                walls.add(p)
            elif t["debris"][i, j] > 0:
                debris[p] = int(t["debris"][i, j])
    return walls, debris


def plan_next_cell(view: PublicView, goal_pos: tuple, excluded_cells, *, observed_walls=()) -> Optional[tuple]:
    h, w = view.grid_shape
    walls, debris = _known_map(view)
    walls.update(observed_walls)
    excluded = set(excluded_cells or ())
    start, goal = tuple(view.robot_pos), tuple(goal_pos)
    if start == goal:
        return None

    def blocked(p):
        x, y = p
        return not (0 <= x < w and 0 <= y < h) or p in walls

    def diag_blocked(p, d):
        a = blocked((p[0] + d[0], p[1]))
        b = blocked((p[0], p[1] + d[1]))
        return (a or b) if DIAGONAL_BLOCK_RULE == "any" else (a and b)

    def heur(p):
        return max(abs(p[0] - goal[0]), abs(p[1] - goal[1]))

    best = {start: 0}
    parent = {start: None}
    heap = [(heur(start), 0, 0, start)]
    n = 1
    while heap:
        _, g, _, p = heapq.heappop(heap)
        if p == goal:
            break
        if g > best[p]:
            continue
        for d in DIRS:
            q = (p[0] + d[0], p[1] + d[1])
            if blocked(q) or (q in excluded and q != goal):
                continue
            if d[0] and d[1] and diag_blocked(p, d):
                continue
            c = cell_entry_cost(debris.get(q, 0))
            if c is None:
                continue
            ng = g + c
            if ng < best.get(q, 1 << 30):
                best[q] = ng
                parent[q] = p
                heapq.heappush(heap, (ng + heur(q), ng, n, q))
                n += 1
    if goal not in parent:
        return None
    node = goal
    while parent[node] != start:
        node = parent[node]
    return node


# ---------------------------------------------------------------------------
# 임시 관측 인코더. 최종 필드·순서는 ③이 정한다.
# ---------------------------------------------------------------------------
def encode_observation(view: PublicView) -> np.ndarray:
    t = view.terrain
    h, w = view.grid_shape
    rx, ry = view.robot_pos

    unjoined = np.zeros((3, 3), dtype=bool)
    with_robot = np.zeros((3, 3), dtype=bool)
    for s in view.survivors:
        if s.pos is None or not s.visible:
            continue
        i, j = s.pos[1] - ry + 1, s.pos[0] - rx + 1
        if 0 <= i < 3 and 0 <= j < 3:
            if s.status == SurvivorStatus.NOT_JOINED:
                unjoined[i, j] = True
            else:
                with_robot[i, j] = True
    deb = t["debris"]
    channels = [t["floor"], t["wall"], t["exit"], t["occluded"], t["out_of_map"],
                deb == 1, deb == 2, deb == 3, t["warning"], unjoined, with_robot]
    parts = [np.stack(channels).astype(OBS_DTYPE).ravel()]            # 11 × 9 = 99

    def norm(p):
        return [p[0] / (w - 1), p[1] / (h - 1)] if p is not None else [-1.0, -1.0]

    vec = norm(view.robot_pos)
    for s in view.survivors:
        vec += norm(s.pos)
    for e in view.exits:
        vec += norm(e)
    vec += [view.tick / view.max_tick, float(view.robot_moved)]
    for s in view.survivors:
        vec += list(np.eye(len(SurvivorStatus))[int(s.status)])
        vec += list(np.eye(len(MoveOutcome))[int(s.last_outcome)])
    vec += list(np.eye(len(TaskKind))[int(view.task.kind)]) + [view.task.progress]
    sp = view.support
    vec += [float(sp.requested), float(sp.target == 0), float(sp.target == 1),
            sp.elapsed / view.max_tick]
    vec += list(np.eye(len(Goal))[int(view.goal)])
    if view.target_cell is not None:
        vec += [1.0, float(view.target_cell[0] - rx), float(view.target_cell[1] - ry)]
    else:
        vec += [0.0, 0.0, 0.0]
    parts.append(np.asarray(vec, dtype=OBS_DTYPE))
    return np.concatenate(parts)
