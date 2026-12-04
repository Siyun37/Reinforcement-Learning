"""
randomness.py - 시나리오 난수 관리 (담당: ①)

목적: 같은 시나리오 seed라면 어떤 정책이 어떻게 행동하든
위험도 변화·붕괴·경고·이동 판정이 똑같이 일어나도록 한다 (9장 "공정한 비교").

방법
- 시나리오 seed 하나에서 용도별 난수 스트림을 분리한다.
- 행동과 무관한 난수는 에피소드 시작 때 표(array)로 전부 미리 만든다.
  - risk_u[check, y, x]   : 10 tick마다 위험도 상승 판정
  - collapse_u[tick, y, x]: 붕괴 시 생성되는 잔해 단계 추첨
  - warn_u[tick, y, x]    : 칸별 경고 발생 판정 (보이는 칸만 꺼내 씀)
  - move_u[s, k]          : 생존자 s의 k번째 이동 시도 판정
"""
from __future__ import annotations

import numpy as np

from world import H, W


class HazardRandom:
    def __init__(
        self,
        scenario_seed: int,
        max_tick: int = 600,
        check_interval: int = 10,
        shape: tuple = (H, W),
        n_survivors: int = 2,
    ):
        self.scenario_seed = int(scenario_seed)
        self.max_tick = int(max_tick)
        self.check_interval = int(check_interval)

        ss = np.random.SeedSequence(self.scenario_seed)
        gen_ss, sc_ss, risk_ss, col_ss, warn_ss, move_ss, extra_ss = ss.spawn(7)

        # 지도 생성용 (재시도 횟수에 따라 소비량이 달라져도 다른 스트림에 영향 없음)
        self.gen = np.random.default_rng(gen_ss)
        # 생존자 유형·지원 지연 D 등 시나리오 변수용
        self.scenario = np.random.default_rng(sc_ss)

        n_checks = self.max_tick // self.check_interval + 1
        self.risk_u = np.random.default_rng(risk_ss).random((n_checks, *shape), dtype=np.float32)
        self.collapse_u = np.random.default_rng(col_ss).random((self.max_tick + 1, *shape), dtype=np.float32)
        self.warn_u = np.random.default_rng(warn_ss).random((self.max_tick + 1, *shape), dtype=np.float32)

        # 생존자별 "k번째 이동 시도"에 쓸 난수. 넘기 시작 추첨도 이동 시도 1회로 센다.
        self.move_u = np.random.default_rng(move_ss).random((n_survivors, self.max_tick + 1), dtype=np.float32)
        self._move_count = [0] * n_survivors

        # 그 밖에 ②·③이 필요할 때 쓰는 별도 스트림
        self.extra = np.random.default_rng(extra_ss)

    def next_move_u(self, survivor_id: int) -> float:
        """생존자 survivor_id의 다음 이동 시도용 난수 [0, 1). ②가 성공 판정에 사용.

        사용 예: success = rng.next_move_u(s) < move_prob
        """
        k = self._move_count[survivor_id]
        if k >= self.move_u.shape[1]:
            raise IndexError("이동 시도 횟수가 max_tick을 넘었습니다.")
        self._move_count[survivor_id] = k + 1
        return float(self.move_u[survivor_id, k])

    def reset_move_counters(self) -> None:
        self._move_count = [0] * len(self._move_count)