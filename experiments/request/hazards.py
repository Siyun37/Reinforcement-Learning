"""
hazards.py - 위험도 변화와 붕괴 (담당: ①)

문서 3장 규칙
- 위험칸을 10 tick마다 독립 판정: 1→2 5%, 2→3 8%, 자연 하락 없음
- 위험도 0은 변하지 않음 (시작점 주변 안전 칸은 영원히 안전)
- 위험도 3: 15 tick 연속 유지 후 붕괴
  - 붕괴 후 위험도 1, 타이머 0
  - 생성 잔해 단계: 1단계 55% / 2단계 30% / 3단계 15%
  - 잔해가 있던 칸: 최종 단계 = max(기존 단계, 뽑은 단계)

tick 경계 (②와 맞출 것)
- advance_hazards(world, t)는 step()에서 시간이 t로 증가한 직후 1번 호출한다 (t = 1, 2, ...).
- tick t에 위험도 3이 된 칸은 tick t + 15에 붕괴한다.
- 한 tick 안의 순서: ① 위험도 3 타이머 증가·붕괴 → ② (t가 10의 배수이면) 위험도 상승 판정
  이번 tick에 붕괴한 칸은 같은 tick의 상승 판정에서 제외한다.

보호 칸(protected_cells): 발견 전 B 칸 등. 위험도 변화와 타이머를 멈춘다.
로봇·생존자 사망, 제거 진행도 초기화는 반환된 붕괴 칸 목록을 보고 ②가 처리한다.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from world import World

CHECK_INTERVAL = 10
RISK_UP_PROB = {1: 0.05, 2: 0.08}
COLLAPSE_DELAY = 15
COLLAPSE_STAGE_PROBS = (0.55, 0.30, 0.15)   # 1, 2, 3단계
WARNING_PROB = (0.0, 0.2, 0.5, 0.8)        # 위험도 0, 1, 2, 3

_COLLAPSE_CUM = np.cumsum(COLLAPSE_STAGE_PROBS)


def sample_collapse_stage(u: float) -> int:
    """[0, 1) 난수 하나로 붕괴 잔해 단계(1~3)를 뽑는다."""
    return int(np.searchsorted(_COLLAPSE_CUM, u, side="right")) + 1


def _protected_mask(shape: tuple, protected_cells: Iterable[tuple]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for x, y in protected_cells or ():
        mask[y, x] = True
    return mask


def advance_hazards(world: World, tick: int, protected_cells: Iterable[tuple] = ()) -> list:
    """tick 시점의 위험도·붕괴를 갱신하고, 이번 tick에 붕괴한 칸 [(x, y), ...]를 반환."""
    rng = world.rng
    if rng is None:
        raise ValueError("world.rng(HazardRandom)가 필요합니다.")
    if not (1 <= tick <= rng.max_tick):
        raise ValueError(f"tick은 1~{rng.max_tick} 범위여야 합니다: {tick}")

    risk = world.risk
    timer = world.risk3_timer
    prot = _protected_mask(risk.shape, protected_cells)

    # ① 위험도 3 타이머 증가와 붕괴
    lvl3 = (risk == 3) & ~prot
    timer[lvl3] += 1
    collapse_mask = lvl3 & (timer >= COLLAPSE_DELAY)

    collapsed = []
    ys, xs = np.nonzero(collapse_mask)
    for y, x in zip(ys.tolist(), xs.tolist()):
        stage = sample_collapse_stage(float(rng.collapse_u[tick, y, x]))
        world.debris[y, x] = max(int(world.debris[y, x]), stage)
        risk[y, x] = 1
        timer[y, x] = 0
        collapsed.append((x, y))

    # ② 10 tick마다 위험도 상승 판정
    if tick % CHECK_INTERVAL == 0:
        u = rng.risk_u[tick // CHECK_INTERVAL]
        eligible = ~prot & ~collapse_mask
        up2 = eligible & (risk == 2) & (u < RISK_UP_PROB[2])
        up1 = eligible & (risk == 1) & (u < RISK_UP_PROB[1])
        risk[up2] = 3
        timer[up2] = 0
        risk[up1] = 2

    return collapsed


def warning_at(world: World, tick: int, x: int, y: int) -> bool:
    """칸 (x, y)에 tick 시점 경고가 뜨는지. 보이는 칸인지는 호출하는 쪽(visibility.py)이 판단."""
    r = int(world.risk[y, x])
    if r <= 0 or world.wall[y, x]:
        return False
    return bool(world.rng.warn_u[tick, y, x] < WARNING_PROB[r])