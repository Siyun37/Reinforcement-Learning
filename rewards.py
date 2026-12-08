"""
rewards.py - 보상 (담당: ②, 문서 8장)

- 구조 1명당 +10 (출구 도착 tick 또는 인계 완료 tick에 지급)
- 두 명 모두 구조되는 tick에 보너스 +10
- 설정 시 B의 최초 합류 tick에 별도 보상
- 매 tick 시간 비용 -1/300 (에피소드가 끝날 때까지)
- 지원 요청 -1 (요청한 tick)
- 시간 종료·잘못된 행동에 대한 별도 벌점 없음
"""
from __future__ import annotations

from contracts import N_SURVIVORS, EnvConfig


def compute_reward(cfg: EnvConfig, n_rescued_now: int, n_rescued_total: int,
                   requested_now: bool, *, b_joined_now: bool = False) -> tuple:
    terms = {
        "rescue": cfg.rescue_reward * n_rescued_now,
        "bonus": cfg.both_rescued_bonus if (n_rescued_now > 0 and n_rescued_total == N_SURVIVORS) else 0.0,
        "time": -cfg.time_cost_per_tick,
        "request": -cfg.request_cost if requested_now else 0.0,
        "b_join": cfg.b_join_reward if b_joined_now else 0.0,
    }
    return float(sum(terms.values())), terms
