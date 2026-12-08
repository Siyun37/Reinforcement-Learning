"""
generation.py - 시나리오 생성 (담당: ①)

문서 1장 기준
- 지도: 바깥 벽 포함 17×17, 벽 안쪽 15×15 (225칸). 출구 2개는 바깥 벽 위 통로 칸, 서로 체비쇼프 거리 7칸 이상
- 벽: 모든 통로 칸이 하나로 연결되도록 생성 (갇힌 칸 없음 = 한 면은 뚫려 있음)
- 생존자 A(= 로봇 시작점), B 위치 랜덤. 유형 독립, 경상 7 : 중상 3
- 초기 잔해 34~45칸, 군집 중심 4~7개 + 단독 잔해
  - 단계는 "시작점에서의 거리 표"로 뽑고, 군집 중심에 가까울수록 높은 단계 가중치를 준다
    (거리 표에서 0%인 단계는 그대로 0% → 시작점 0~4칸에는 3단계가 생기지 않음)
- 최소 이동 경로는 따로 확보하지 않음 (모든 잔해는 제거 가능). 벽 기준 연결성만 보장
- 초기 위험도: 안전 칸 = 시작점 맨해튼 거리 2칸 이내 + 나머지
  위험도 2: 3구역 × 2칸 (시작점에서 5칸 이상), 위험도 1: 위험도 2 주변 16칸 + 분산 8칸
  잔해 칸은 위험 칸 후보에서 제외
- 출구 중심 3×3은 초기 잔해도, 위험도도 두지 않음 → 끝까지 잔해가 생기지 않음 (GenConfig.exit_clear_radius)

사용
    from generation import generate_scenario, GenConfig
    world = generate_scenario(GenConfig(), seed=123)
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

from randomness import HazardRandom
from world import (
    H, LIGHT, SEVERE, W, World, bfs_distances, chebyshev, connected_components, manhattan,
)


@dataclass
class GenConfig:
    height: int = H
    width: int = W
    max_tick: int = 600
    max_tries: int = 500

    # 벽
    n_wall_segments: tuple = (5, 8)       # 내부 벽 조각 수 (양 끝 포함)
    wall_segment_len: tuple = (3, 10)     # 벽 조각 길이
    door_min_len: int = 4                 # 이 길이 이상인 벽 조각에는 문(빈칸) 1개
    max_interior_wall_ratio: float = 0.25 # 벽 안쪽 225칸 중 내부 벽 비율 상한
    min_passable_cells: int = 150

    # 출구
    min_exit_chebyshev: int = 7

    # 생존자·지원
    severe_prob: float = 0.3
    min_ab_distance: int = 1              # A-B 최소 이동 칸 수 (문서: 랜덤)
    max_ab_distance: int | None = None    # A-B 최대 이동 칸 수 (None = 제한 없음, curriculum용)
    max_exit_distance: int | None = None  # A와 B 각각 가장 가까운 출구까지 최대 이동 칸 수 (curriculum용)
    support_delay_range: tuple = (30, 50)

    # 잔해
    n_debris_range: tuple = (34, 45)
    n_cluster_centers: tuple = (4, 7)
    cluster_radius: int = 2
    cluster_fraction: float = 0.75        # 잔해 중 군집에 배치하는 비율 (나머지는 단독 잔해)
    min_center_spacing: int = 3
    debris_protect_radius: int = 1        # 시작점 주변 보호 구역 (체비쇼프). 0이면 시작 칸만
    exit_clear_radius: int = 1            # 출구 중심 이 체비쇼프 거리 이내(1 → 3×3)는 잔해·위험도 0. -1이면 해제
    # 시작점에서의 이동 칸 수별 단계 확률 (1, 2, 3단계)
    stage_table: tuple = (
        (4, (0.80, 0.20, 0.00)),
        (8, (0.55, 0.35, 0.10)),
        (None, (0.40, 0.35, 0.25)),
    )
    # 군집 중심과의 체비쇼프 거리 0, 1일 때 높은 단계 가중치 (stage k의 가중치 × boost^(k-1))
    center_stage_boost: tuple = (2.0, 1.4)
    density_block: int = 5                # 밀도 검사 블록 크기 (5×5 → 9구역)
    max_debris_per_block: int = 12

    # 위험도
    safe_radius_manhattan: int = 2
    n_risk2_zones: int = 3
    risk2_cells_per_zone: int = 2
    risk2_min_dist_from_start: int = 5    # 체비쇼프
    min_zone_spacing: int = 3
    n_risk1_near: int = 16
    n_risk1_scattered: int = 8


class GenerationFailed(Exception):
    pass


# ---------------------------------------------------------------------------
# 단계별 생성 함수
# ---------------------------------------------------------------------------
def _gen_walls(rng: np.random.Generator, cfg: GenConfig) -> np.ndarray:
    h, w = cfg.height, cfg.width
    wall = np.zeros((h, w), dtype=bool)
    wall[0, :] = wall[-1, :] = True
    wall[:, 0] = wall[:, -1] = True
    interior = (h - 2) * (w - 2)

    n = int(rng.integers(cfg.n_wall_segments[0], cfg.n_wall_segments[1] + 1))
    for _ in range(n):
        L = int(rng.integers(cfg.wall_segment_len[0], cfg.wall_segment_len[1] + 1))
        if rng.random() < 0.5:   # 가로
            y = int(rng.integers(2, h - 2))
            x0 = int(rng.integers(1, w - L))
            cells = [(x0 + i, y) for i in range(L)]
        else:                    # 세로
            x = int(rng.integers(2, w - 2))
            y0 = int(rng.integers(1, h - L))
            cells = [(x, y0 + i) for i in range(L)]
        door = int(rng.integers(0, L)) if L >= cfg.door_min_len else -1
        for i, (cx, cy) in enumerate(cells):
            if i != door:
                wall[cy, cx] = True
        if wall[1:-1, 1:-1].sum() / interior > cfg.max_interior_wall_ratio:
            break

    # 가장 큰 연결 요소만 남기고 나머지 통로는 벽으로 막음 → 모든 통로가 연결됨
    labels = connected_components(wall)
    if labels.max() < 0:
        raise GenerationFailed("no_passable")
    sizes = np.bincount(labels[labels >= 0])
    keep = int(np.argmax(sizes))
    wall[(labels >= 0) & (labels != keep)] = True

    if int((~wall).sum()) < cfg.min_passable_cells:
        raise GenerationFailed("too_few_passable")
    return wall


def _place_exits(rng: np.random.Generator, wall: np.ndarray, cfg: GenConfig) -> list:
    h, w = wall.shape
    cands = []
    for x in range(1, w - 1):
        if not wall[1, x]:
            cands.append((x, 0))
        if not wall[h - 2, x]:
            cands.append((x, h - 1))
    for y in range(1, h - 1):
        if not wall[y, 1]:
            cands.append((0, y))
        if not wall[y, w - 2]:
            cands.append((w - 1, y))
    if len(cands) < 2:
        raise GenerationFailed("no_exit_candidates")

    order = rng.permutation(len(cands))
    first = cands[int(order[0])]
    far = [c for c in cands if chebyshev(c, first) >= cfg.min_exit_chebyshev]
    if not far:
        raise GenerationFailed("exits_too_close")
    second = far[int(rng.integers(0, len(far)))]
    for ex, ey in (first, second):
        wall[ey, ex] = False
    return [first, second]


def _interior_floor_cells(wall: np.ndarray, exits: list) -> list:
    h, w = wall.shape
    ex = {tuple(e) for e in exits}
    return [(x, y) for y in range(1, h - 1) for x in range(1, w - 1)
            if not wall[y, x] and (x, y) not in ex]


def exit_distance_map(wall: np.ndarray, exits: list) -> np.ndarray:
    """각 칸에서 가장 가까운 출구까지 이동 칸 수 (벽만 고려). 도달 불가는 -1."""
    maps = [bfs_distances(wall, tuple(e)) for e in exits]
    stack = np.stack([np.where(m < 0, np.iinfo(np.int32).max, m) for m in maps])
    out = stack.min(axis=0)
    out[out == np.iinfo(np.int32).max] = -1
    return out.astype(np.int32)


def _place_survivors(rng: np.random.Generator, wall: np.ndarray, exits: list, cfg: GenConfig):
    floor = _interior_floor_cells(wall, exits)
    if cfg.max_exit_distance is not None:
        d_exit = exit_distance_map(wall, exits)
        floor = [c for c in floor if 0 <= d_exit[c[1], c[0]] <= cfg.max_exit_distance]
        if len(floor) < 2:
            raise GenerationFailed("no_cells_near_exit")
    a = floor[int(rng.integers(0, len(floor)))]
    dist = bfs_distances(wall, a)
    b_cands = [c for c in floor if c != a and dist[c[1], c[0]] >= cfg.min_ab_distance]
    if cfg.max_ab_distance is not None:
        b_cands = [c for c in b_cands if dist[c[1], c[0]] <= cfg.max_ab_distance]
    if not b_cands:
        raise GenerationFailed("no_b_candidates")
    b = b_cands[int(rng.integers(0, len(b_cands)))]
    return a, b, dist


def _near_exit(c: tuple, exits: list, cfg: GenConfig) -> bool:
    """출구 보호 구역(출구 중심 체비쇼프 exit_clear_radius 이내)에 속하는지."""
    if cfg.exit_clear_radius < 0:
        return False
    return any(chebyshev(c, e) <= cfg.exit_clear_radius for e in exits)


def _stage_probs(cfg: GenConfig, d_start: int) -> np.ndarray:
    for max_d, probs in cfg.stage_table:
        if max_d is None or d_start <= max_d:
            return np.array(probs, dtype=float)
    return np.array(cfg.stage_table[-1][1], dtype=float)


def _place_debris(rng: np.random.Generator, wall: np.ndarray, exits: list, a: tuple, b: tuple,
                  dist_start: np.ndarray, cfg: GenConfig) -> np.ndarray:
    h, w = wall.shape
    debris = np.zeros((h, w), dtype=np.int8)
    floor = _interior_floor_cells(wall, exits)
    cand = [c for c in floor
            if c != b and chebyshev(c, a) > cfg.debris_protect_radius
            and not _near_exit(c, exits, cfg)]
    cand_set = set(cand)

    n_total = int(rng.integers(cfg.n_debris_range[0], cfg.n_debris_range[1] + 1))
    if len(cand) < n_total:
        raise GenerationFailed("too_few_debris_candidates")

    # 3. 군집 중심 선정
    k = int(rng.integers(cfg.n_cluster_centers[0], cfg.n_cluster_centers[1] + 1))
    centers = []
    for idx in rng.permutation(len(cand)):
        c = cand[int(idx)]
        if all(chebyshev(c, o) >= cfg.min_center_spacing for o in centers):
            centers.append(c)
            if len(centers) == k:
                break
    if len(centers) < cfg.n_cluster_centers[0]:
        raise GenerationFailed("too_few_centers")

    # 4. 중심 주변에 군집 잔해 배치
    chosen = set()
    n_cluster = int(round(n_total * cfg.cluster_fraction))
    quotas = np.full(len(centers), n_cluster // len(centers))
    quotas[: n_cluster % len(centers)] += 1
    for c, q in zip(centers, quotas.tolist()):
        chosen.add(c)
        q -= 1
        local = [p for p in cand_set - chosen
                 if chebyshev(p, c) <= cfg.cluster_radius]
        if q > 0 and local:
            wts = np.array([math.exp(-chebyshev(p, c)) for p in local])
            take = min(q, len(local))
            pick = rng.choice(len(local), size=take, replace=False, p=wts / wts.sum())
            chosen.update(local[int(i)] for i in pick)

    # 6. 빈 지역에 단독 잔해 추가
    remain = n_total - len(chosen)
    if remain > 0:
        far = [p for p in cand if p not in chosen
               and all(chebyshev(p, c) >= cfg.cluster_radius + 1 for c in centers)]
        pool = far if len(far) >= remain else [p for p in cand if p not in chosen]
        if len(pool) < remain:
            raise GenerationFailed("too_few_single_candidates")
        pick = rng.choice(len(pool), size=remain, replace=False)
        chosen.update(pool[int(i)] for i in pick)

    # 5. 단계 결정: 시작점 거리 표 × 군집 중심 가중치
    for (x, y) in sorted(chosen):
        probs = _stage_probs(cfg, int(dist_start[y, x]))
        dc = min(chebyshev((x, y), c) for c in centers)
        if dc < len(cfg.center_stage_boost):
            boost = cfg.center_stage_boost[dc]
            probs = probs * np.array([1.0, boost, boost ** 2])
        probs = probs / probs.sum()
        debris[y, x] = int(rng.choice(3, p=probs)) + 1

    # 7. 지역별 밀도 검사 (벽 기준 연결성은 _gen_walls에서 이미 보장)
    s = cfg.density_block
    for by in range(0, h, s):
        for bx in range(0, w, s):
            if int((debris[by:by + s, bx:bx + s] > 0).sum()) > cfg.max_debris_per_block:
                raise GenerationFailed("debris_density")
    return debris


def _place_risk(rng: np.random.Generator, wall: np.ndarray, debris: np.ndarray, a: tuple,
                cfg: GenConfig, exits: list = ()) -> np.ndarray:
    h, w = wall.shape
    risk = np.zeros((h, w), dtype=np.int8)
    cand = [(x, y) for y in range(h) for x in range(w)
            if not wall[y, x] and debris[y, x] == 0 and not _near_exit((x, y), exits, cfg)
            and manhattan((x, y), a) > cfg.safe_radius_manhattan]
    cand_set = set(cand)

    # 위험도 2: 구역마다 2칸 (시작점에서 체비쇼프 5칸 이상)
    far = [c for c in cand if chebyshev(c, a) >= cfg.risk2_min_dist_from_start]
    lvl2, seeds = set(), []
    for idx in (rng.permutation(len(far)) if cfg.n_risk2_zones > 0 else []):
        s = far[int(idx)]
        if s in lvl2 or any(chebyshev(s, o) < cfg.min_zone_spacing for o in seeds):
            continue
        partners = [(s[0] + dx, s[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                    if (dx, dy) != (0, 0)]
        partners = [p for p in partners if p in cand_set and p not in lvl2
                    and chebyshev(p, a) >= cfg.risk2_min_dist_from_start]
        if len(partners) < cfg.risk2_cells_per_zone - 1:
            continue
        pick = rng.choice(len(partners), size=cfg.risk2_cells_per_zone - 1, replace=False)
        zone = [s] + [partners[int(i)] for i in pick]
        seeds.append(s)
        lvl2.update(zone)
        if len(seeds) == cfg.n_risk2_zones:
            break
    if len(seeds) < cfg.n_risk2_zones:
        raise GenerationFailed("risk2_zones")

    def _dist_to_lvl2(c):
        return min((chebyshev(c, z) for z in lvl2), default=10 ** 6)

    # 위험도 1: 위험도 2 주변 16칸
    lvl1 = set()
    if cfg.n_risk1_near > 0:
        near = []
        for radius in (1, 2):
            near = [c for c in cand if c not in lvl2 and _dist_to_lvl2(c) <= radius]
            if len(near) >= cfg.n_risk1_near:
                break
        if len(near) < cfg.n_risk1_near:
            raise GenerationFailed("risk1_near")
        pick = rng.choice(len(near), size=cfg.n_risk1_near, replace=False)
        lvl1 = {near[int(i)] for i in pick}

    # 위험도 1: 나머지 8칸은 맵 곳곳에 분산
    if cfg.n_risk1_scattered > 0:
        rest = [c for c in cand if c not in lvl2 and c not in lvl1]
        spread = [c for c in rest if _dist_to_lvl2(c) > 2]
        pool = spread if len(spread) >= cfg.n_risk1_scattered else rest
        if len(pool) < cfg.n_risk1_scattered:
            raise GenerationFailed("risk1_scattered")
        pick = rng.choice(len(pool), size=cfg.n_risk1_scattered, replace=False)
        lvl1.update(pool[int(i)] for i in pick)

    for x, y in lvl2:
        risk[y, x] = 2
    for x, y in lvl1:
        risk[y, x] = 1
    return risk


# ---------------------------------------------------------------------------
# 공개 함수
# ---------------------------------------------------------------------------
def generate_scenario(config: GenConfig | None = None, seed: int = 0, return_stats: bool = False):
    """시나리오 seed로 World를 만든다. 같은 seed → 항상 같은 World."""
    cfg = config or GenConfig()
    hz = HazardRandom(seed, max_tick=cfg.max_tick, shape=(cfg.height, cfg.width))
    rng = hz.gen
    fails = Counter()

    for attempt in range(1, cfg.max_tries + 1):
        try:
            wall = _gen_walls(rng, cfg)
            exits = _place_exits(rng, wall, cfg)
            a, b, dist_start = _place_survivors(rng, wall, exits, cfg)
            debris = _place_debris(rng, wall, exits, a, b, dist_start, cfg)
            risk = _place_risk(rng, wall, debris, a, cfg, exits)
        except GenerationFailed as e:
            fails[str(e)] += 1
            continue

        types = [SEVERE if hz.scenario.random() < cfg.severe_prob else LIGHT for _ in range(2)]
        d_lo, d_hi = cfg.support_delay_range
        delay = int(hz.scenario.integers(d_lo, d_hi + 1))
        world = World(
            wall=wall,
            debris=debris,
            risk=risk,
            risk3_timer=np.zeros(wall.shape, dtype=np.int16),
            exits=exits,
            start=a,
            survivor_pos=[a, b],
            survivor_type=types,
            support_delay=delay,
            seed=int(seed),
            rng=hz,
        )
        if return_stats:
            return world, {"attempts": attempt, "fails": dict(fails)}
        return world

    raise RuntimeError(f"시나리오 생성 실패 (seed={seed}): {dict(fails)}")


# ---------------------------------------------------------------------------
# 고정 테스트 지도 (②·③이 ①의 생성기를 기다리지 않고 작업할 때 사용)
# ---------------------------------------------------------------------------
# 기호: '#' 벽, '.' 통로, 'E' 출구, 'A' 생존자 A(로봇 시작), 'B' 생존자 B, '1'~'3' 잔해
FIXED_MAPS = {
    "basic": [
        "#################",
        "#A......#.......#",
        "#.......#...2...#",
        "#..1.........3..E",
        "#.......#.......#",
        "#.......#.......#",
        "####.####.......#",
        "#.........#####.#",
        "#..2......#.....#",
        "#.........#..B..#",
        "######.####.....#",
        "#.........1.....#",
        "#.###.......###.#",
        "#.......2.......#",
        "#...............#",
        "#...............#",
        "########E########",
    ],
    # 잔해·위험 없는 빈 방. 이동·부축 규칙만 확인할 때
    "empty": [
        "#################",
        "#A..............#",
        "#...............#",
        "#...............#",
        "#...............#",
        "#...............#",
        "#...............#",
        "#...............E",
        "#...............#",
        "#...............#",
        "#...............#",
        "#...............#",
        "#...............#",
        "#............B..#",
        "#...............#",
        "#...............#",
        "###E#############",
    ],
}


def from_ascii(lines: list, risk_lines: list | None = None, survivor_type=(LIGHT, SEVERE),
               support_delay: int = 40, seed: int = 0, max_tick: int = 600) -> World:
    """문자열 지도로 World를 만든다. risk_lines는 같은 크기의 '0'~'3' 문자열 (그 외 문자는 0)."""
    h, w = len(lines), len(lines[0])
    if any(len(r) != w for r in lines):
        raise ValueError("모든 줄의 길이가 같아야 합니다.")
    wall = np.zeros((h, w), dtype=bool)
    debris = np.zeros((h, w), dtype=np.int8)
    risk = np.zeros((h, w), dtype=np.int8)
    exits, a, b = [], None, None
    for y, row in enumerate(lines):
        for x, ch in enumerate(row):
            if ch == "#":
                wall[y, x] = True
            elif ch == "E":
                exits.append((x, y))
            elif ch == "A":
                a = (x, y)
            elif ch == "B":
                b = (x, y)
            elif ch in "123":
                debris[y, x] = int(ch)
    if a is None or b is None:
        raise ValueError("지도에 A와 B가 있어야 합니다.")
    if risk_lines is not None:
        for y, row in enumerate(risk_lines):
            for x, ch in enumerate(row):
                if ch in "0123" and not wall[y, x]:
                    risk[y, x] = int(ch)
    return World(
        wall=wall, debris=debris, risk=risk,
        risk3_timer=np.zeros((h, w), dtype=np.int16),
        exits=exits, start=a, survivor_pos=[a, b],
        survivor_type=list(survivor_type), support_delay=support_delay,
        seed=seed, rng=HazardRandom(seed, max_tick=max_tick, shape=(h, w)),
    )


def make_fixed_world(name: str = "basic", **kwargs) -> World:
    return from_ascii(FIXED_MAPS[name], **kwargs)


# ---------------------------------------------------------------------------
# 생성 통계: python generation.py --n 300
# ---------------------------------------------------------------------------
def _stats(n: int, seed0: int) -> None:
    from hazards import advance_hazards

    cfg = GenConfig()
    t0 = time.perf_counter()
    rows = []
    for s in range(seed0, seed0 + n):
        world, st = generate_scenario(cfg, seed=s, return_stats=True)
        stages = np.bincount(world.debris[world.debris > 0], minlength=4)[1:]
        collapses = 0
        protected = [tuple(world.survivor_pos[1])]
        for t in range(1, cfg.max_tick + 1):
            collapses += len(advance_hazards(world, t, protected))
        rows.append({
            "attempts": st["attempts"],
            "passable": int((~world.wall).sum()),
            "debris": int(stages.sum()),
            "s1": int(stages[0]), "s2": int(stages[1]), "s3": int(stages[2]),
            "collapses": collapses,
            "severe": sum(t == SEVERE for t in world.survivor_type),
        })
    dt = time.perf_counter() - t0

    def mean(k):
        return float(np.mean([r[k] for r in rows]))

    tot = sum(r["debris"] for r in rows)
    print(f"시나리오 {n}개 (생성 + 600 tick 붕괴 시뮬레이션) {dt:.1f}초")
    print(f"평균 생성 시도 횟수      : {mean('attempts'):.2f}")
    print(f"평균 통로 칸 수          : {mean('passable'):.1f}")
    print(f"평균 초기 잔해 칸 수     : {mean('debris'):.1f}")
    print("초기 잔해 단계 비율      : "
          f"1단계 {sum(r['s1'] for r in rows) / tot:.0%} / "
          f"2단계 {sum(r['s2'] for r in rows) / tot:.0%} / "
          f"3단계 {sum(r['s3'] for r in rows) / tot:.0%}")
    print(f"600 tick 평균 붕괴 횟수  : {mean('collapses'):.1f}")
    print(f"에피소드당 평균 중상자 수: {mean('severe'):.2f}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed0", type=int, default=0)
    args = ap.parse_args()
    _stats(args.n, args.seed0)