"""
world.py - 공용 자료 구조와 지형 헬퍼 (담당: ①)

좌표 규칙
- (x, y): x는 오른쪽, y는 아래쪽으로 증가
- numpy 배열 접근은 grid[y, x]

이 파일의 이동 규칙(can_move)은 ②의 로봇·생존자 이동, ③의 A*, ①의 생존자 추종 경로가
모두 같이 사용해야 한다. 규칙을 바꿀 때는 이 파일만 고친다.
"""
from __future__ import annotations

import copy
import heapq
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np

# 바깥 벽 포함 17×17 → 벽 안쪽 15×15 (225칸)
H = 17
W = 17

# 8방향 순서: 위 → 오른쪽 위 → 오른쪽 → 오른쪽 아래 → 아래 → 왼쪽 아래 → 왼쪽 → 왼쪽 위
DIRS = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
DIR_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
ORTHO_DIRS = ((0, -1), (1, 0), (0, 1), (-1, 0))

SURVIVOR_A = 0
SURVIVOR_B = 1
LIGHT = "light"
SEVERE = "severe"

# 잔해 넘기 시간 (팀 합의)
#   어떤 칸이든 들어가는 데 1 tick, 잔해 칸이면 그 칸 위에서 추가로 넘기 tick(1단계 2, 2단계 5)
#   예) 통로 → 2단계 잔해 → 통로 = 진입 1 + 넘기 5 + 나가기(다음 칸 진입) 1 = 7 tick
# CROSS_TICKS = 경로 계산용 "칸 진입 비용" (진입 + 넘기). 3단계는 통과 불가.
ENTER_TICKS = 1
CROSS_EXTRA_TICKS = {1: 2, 2: 5}
CROSS_TICKS = {s: ENTER_TICKS + CROSS_EXTRA_TICKS.get(s, 0) for s in (0, 1, 2)}   # {0: 1, 1: 3, 2: 6}
DEBRIS_IMPASSABLE = 3


def cell_entry_cost(stage: int):
    """경로 계산용 칸 진입 비용. 3단계 이상이면 None(통과 불가)."""
    if stage >= DEBRIS_IMPASSABLE:
        return None
    return CROSS_TICKS[stage]

# 대각선 이동·시야 차단 규칙
#   "both": 대각선 방향과 맞닿은 상하좌우 두 칸이 "모두" 벽이면 차단 (기본값)
#   "any" : 둘 중 "하나라도" 벽이면 차단
# 시야 가림(visibility.py)도 같은 규칙을 쓴다. 팀 합의에 따라 바꿀 것.
DIAGONAL_BLOCK_RULE = "both"


@dataclass
class World:
    """한 에피소드의 지형과 숨겨진 상태.

    변경 권한
    - wall, exits, start: 생성 후 변경하지 않음
    - debris, risk, risk3_timer: ①의 함수(hazards.py, lower_debris)로만 변경
    - survivor_pos: ②가 변경
    - risk, survivor_type: 숨겨진 정보. 정책 입력(public_view)에 넣지 말 것
    """

    wall: np.ndarray          # bool [H, W]
    debris: np.ndarray        # int8 [H, W], 0~3
    risk: np.ndarray          # int8 [H, W], 0~3 (숨김)
    risk3_timer: np.ndarray   # int16 [H, W], 위험도 3을 유지한 tick 수
    exits: list               # [(x, y), (x, y)]
    start: tuple              # (x, y) = 로봇 시작 위치 = A 위치
    survivor_pos: list        # [(x, y), (x, y)], A=0, B=1
    survivor_type: list       # [LIGHT|SEVERE, LIGHT|SEVERE] (숨김)
    support_delay: int        # 지원팀 출동 지연 D
    seed: int = 0
    rng: Any = None           # randomness.HazardRandom

    @property
    def shape(self) -> tuple:
        return self.wall.shape

    def is_exit(self, pos: tuple) -> bool:
        return tuple(pos) in {tuple(e) for e in self.exits}

    def clone(self) -> "World":
        """깊은 복사. rng(난수 표)는 공유한다(읽기 전용이므로)."""
        rng = self.rng
        self.rng = None
        try:
            c = copy.deepcopy(self)
        finally:
            self.rng = rng
        c.rng = rng
        return c


# ---------------------------------------------------------------------------
# 기본 헬퍼
# ---------------------------------------------------------------------------
def in_bounds(x: int, y: int, shape: tuple = (H, W)) -> bool:
    return 0 <= x < shape[1] and 0 <= y < shape[0]


def chebyshev(a: tuple, b: tuple) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def manhattan(a: tuple, b: tuple) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def wall_at(wall: np.ndarray, x: int, y: int) -> bool:
    """지도 밖은 벽으로 취급."""
    if not in_bounds(x, y, wall.shape):
        return True
    return bool(wall[y, x])


def diagonal_blocked(wall: np.ndarray, x: int, y: int, dx: int, dy: int) -> bool:
    """(x, y)에서 (dx, dy) 대각선 방향이 벽 모서리에 막히는지."""
    a = wall_at(wall, x + dx, y)
    b = wall_at(wall, x, y + dy)
    if DIAGONAL_BLOCK_RULE == "any":
        return a or b
    return a and b


def can_move_wall(wall: np.ndarray, pos: tuple, d: tuple) -> bool:
    """벽·지도 경계만 고려한 이동 가능 여부. 잔해는 고려하지 않음."""
    x, y = pos
    dx, dy = d
    nx, ny = x + dx, y + dy
    if wall_at(wall, nx, ny):
        return False
    if dx != 0 and dy != 0 and diagonal_blocked(wall, x, y, dx, dy):
        return False
    return True


def can_move(world: World, pos: tuple, d: tuple) -> bool:
    """벽·경계 기준 이동 가능 여부. 잔해 단계 처리(넘기 시간, 3단계 불가)는 ②가 담당."""
    return can_move_wall(world.wall, pos, d)


def neighbors_wall(wall: np.ndarray, pos: tuple) -> Iterable[tuple]:
    for d in DIRS:
        if can_move_wall(wall, pos, d):
            yield (pos[0] + d[0], pos[1] + d[1])


def is_debris_impassable(world: World, pos: tuple) -> bool:
    return int(world.debris[pos[1], pos[0]]) >= DEBRIS_IMPASSABLE


def lower_debris(world: World, pos: tuple) -> int:
    """잔해를 한 단계 낮춘다. ②가 제거 완료를 판정한 뒤 호출. 바뀐 단계를 반환."""
    x, y = pos
    if world.debris[y, x] > 0:
        world.debris[y, x] -= 1
    return int(world.debris[y, x])


# ---------------------------------------------------------------------------
# 경로 계산
# ---------------------------------------------------------------------------
def bfs_distances(wall: np.ndarray, start: tuple) -> np.ndarray:
    """벽만 고려한 8방향 최소 이동 칸 수. 도달 불가는 -1."""
    dist = np.full(wall.shape, -1, dtype=np.int32)
    sx, sy = start
    if wall_at(wall, sx, sy):
        return dist
    dist[sy, sx] = 0
    q = deque([start])
    while q:
        p = q.popleft()
        for n in neighbors_wall(wall, p):
            if dist[n[1], n[0]] < 0:
                dist[n[1], n[0]] = dist[p[1], p[0]] + 1
                q.append(n)
    return dist


def connected_components(wall: np.ndarray) -> np.ndarray:
    """벽이 아닌 칸의 연결 요소 번호(0부터). 벽은 -1."""
    labels = np.full(wall.shape, -1, dtype=np.int32)
    cur = 0
    for y in range(wall.shape[0]):
        for x in range(wall.shape[1]):
            if wall[y, x] or labels[y, x] >= 0:
                continue
            labels[y, x] = cur
            q = deque([(x, y)])
            while q:
                p = q.popleft()
                for n in neighbors_wall(wall, p):
                    if labels[n[1], n[0]] < 0:
                        labels[n[1], n[0]] = cur
                        q.append(n)
            cur += 1
    return labels


def next_survivor_cell(world: World, survivor_pos: tuple, robot_pos: tuple) -> Optional[tuple]:
    """생존자가 로봇을 따라갈 때 다음에 들어갈 칸.

    - 실제 지도(환경 쪽 정보)로 계산한다. 정책에는 공개되지 않는 계산이다.
    - 8방향 + 대각선 모서리 규칙, 3단계 잔해는 통과 불가
    - 칸에 들어가는 비용: 잔해 없음 1, 1단계 3, 2단계 6 (CROSS_TICKS = 진입 1 + 넘기 시간)
    - 이미 로봇과 같은 칸이면 survivor_pos를 그대로 반환
    - 경로가 없으면 None (②가 "이동 기회 없음"으로 처리)
    """
    start = tuple(survivor_pos)
    goal = tuple(robot_pos)
    if start == goal:
        return start

    best = {start: 0}
    parent = {start: None}
    heap = [(0, 0, start)]
    counter = 1
    while heap:
        cost, _, p = heapq.heappop(heap)
        if p == goal:
            break
        if cost > best.get(p, 1 << 30):
            continue
        for n in neighbors_wall(world.wall, p):
            stage = int(world.debris[n[1], n[0]])
            if stage >= DEBRIS_IMPASSABLE and n != goal:
                continue
            step = CROSS_TICKS.get(stage, CROSS_TICKS[2])
            nc = cost + step
            if nc < best.get(n, 1 << 30):
                best[n] = nc
                parent[n] = p
                heapq.heappush(heap, (nc, counter, n))
                counter += 1

    if goal not in parent:
        return None
    node = goal
    while parent[node] != start:
        node = parent[node]
    return node