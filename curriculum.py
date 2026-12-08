"""
curriculum.py - 쉬운 지도부터 학습시키기 (담당: ①)

난이도 단계
  0: B가 아주 가깝고(2~6칸), A·B 모두 출구에서 8칸 이내, 잔해 4~10칸, 위험 칸 없음, 벽 적음
  1: B 2~10칸, 출구 12칸 이내, 잔해 12~20칸, 위험 칸 조금
  2: B 14칸 이내, 출구 제한 없음, 잔해 24~34칸, 위험 칸 중간
  3: 문서 기본 설정 (GenConfig 기본값). ★ 검증·최종 평가는 반드시 3단계로 ★

생존자 유형 비율(경상 7 : 중상 3), 지원 지연 D, 붕괴 규칙은 모든 단계에서 같다.
curriculum은 "길 찾기 난이도"만 낮춘다.

사용 (② env.py)
    from curriculum import curriculum_config
    class RescueEnv(gym.Env):
        def __init__(self, ..., level=3):
            self.level = level
        def set_curriculum_level(self, level):     # 학습 중 바꿀 때 호출됨
            self.level = int(level)
        def reset(self, seed=None, options=None):
            level = (options or {}).get("level", self.level)
            self.world = generate_scenario(curriculum_config(level), seed=...)

사용 (③ train.py)
    from curriculum import CurriculumSchedule, make_sb3_callback
    schedule = CurriculumSchedule()                       # tick 기준 자동 승급
    model.learn(total_timesteps=5_000_000, callback=make_sb3_callback(schedule))
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from generation import GenConfig

MAX_LEVEL = 3

LEVELS = {
    0: dict(
        max_ab_distance=6, min_ab_distance=2, max_exit_distance=8,
        n_debris_range=(4, 10), n_cluster_centers=(1, 2),
        n_wall_segments=(3, 5),
        n_risk2_zones=0, n_risk1_near=0, n_risk1_scattered=0,
    ),
    1: dict(
        max_ab_distance=10, min_ab_distance=2, max_exit_distance=12,
        n_debris_range=(12, 20), n_cluster_centers=(2, 4),
        n_wall_segments=(4, 6),
        n_risk2_zones=1, n_risk1_near=6, n_risk1_scattered=3,
    ),
    2: dict(
        max_ab_distance=14,
        n_debris_range=(24, 34), n_cluster_centers=(3, 6),
        n_wall_segments=(5, 8),
        n_risk2_zones=2, n_risk1_near=10, n_risk1_scattered=5,
    ),
    3: dict(),   # 문서 기본값
}


def curriculum_config(level: int, base: GenConfig | None = None) -> GenConfig:
    """난이도 단계에 맞는 GenConfig. level 3은 base(기본값) 그대로."""
    level = int(np.clip(level, 0, MAX_LEVEL))
    return replace(base or GenConfig(), **LEVELS[level])


class CurriculumSchedule:
    """학습 tick에 따라 단계를 올린다.

    boundaries : 이 tick을 넘으면 다음 단계 (기본: 0~100만 → 0, ~250만 → 1, ~400만 → 2, 이후 3)
    replay_prob: 현재보다 쉬운 단계를 섞어 뽑을 확률 (이전 단계에서 배운 것을 잊지 않게)
    """

    def __init__(self, boundaries=(1_000_000, 2_500_000, 4_000_000), replay_prob: float = 0.2):
        self.boundaries = tuple(boundaries)
        self.replay_prob = float(replay_prob)

    def level_at(self, ticks: int) -> int:
        return int(sum(ticks >= b for b in self.boundaries))

    def sample_level(self, ticks: int, rng: np.random.Generator) -> int:
        cur = self.level_at(ticks)
        if cur > 0 and rng.random() < self.replay_prob:
            return int(rng.integers(0, cur))
        return cur


class AdaptiveCurriculum:
    """성과 기준으로 단계를 올린다. tick 기준보다 안전하지만 지표를 넘겨줘야 한다.

        cur = AdaptiveCurriculum(threshold=0.6, window=200)
        cur.record(success)        # 에피소드가 끝날 때마다 (예: B 구조 성공 여부)
        level = cur.level
    """

    def __init__(self, threshold: float = 0.6, window: int = 200, start_level: int = 0):
        self.threshold = threshold
        self.window = window
        self.level = start_level
        self._hist: list = []

    def record(self, success: bool) -> int:
        self._hist.append(bool(success))
        self._hist = self._hist[-self.window:]
        if (self.level < MAX_LEVEL and len(self._hist) == self.window
                and float(np.mean(self._hist)) >= self.threshold):
            self.level += 1
            self._hist.clear()
        return self.level


def make_sb3_callback(schedule: CurriculumSchedule, seed: int = 0, verbose: int = 1):
    """stable-baselines3 콜백. 롤아웃마다 각 env에 set_curriculum_level(level)을 호출한다.
    env가 set_curriculum_level 메서드를 가지고 있어야 한다 (② env.py)."""
    from stable_baselines3.common.callbacks import BaseCallback

    class _CurriculumCallback(BaseCallback):
        def __init__(self):
            super().__init__(verbose)
            self.rng = np.random.default_rng(seed)
            self.last_level = None

        def _on_rollout_start(self) -> None:
            n = self.training_env.num_envs
            levels = [schedule.sample_level(self.num_timesteps, self.rng) for _ in range(n)]
            for i, lv in enumerate(levels):
                self.training_env.env_method("set_curriculum_level", lv, indices=i)
            cur = schedule.level_at(self.num_timesteps)
            self.logger.record("curriculum/level", cur)
            if self.verbose and cur != self.last_level:
                print(f"[curriculum] {self.num_timesteps} ticks → 단계 {cur}")
            self.last_level = cur

        def _on_step(self) -> bool:
            return True

    return _CurriculumCallback()


if __name__ == "__main__":
    # 단계별 생성 통계: python curriculum.py
    from generation import exit_distance_map, generate_scenario
    from world import bfs_distances

    for lv in range(MAX_LEVEL + 1):
        cfg = curriculum_config(lv)
        ab, ex, deb, risk, tries = [], [], [], [], []
        for s in range(200):
            w, st = generate_scenario(cfg, seed=10_000 * lv + s, return_stats=True)
            a, b = w.survivor_pos
            ab.append(int(bfs_distances(w.wall, a)[b[1], b[0]]))
            de = exit_distance_map(w.wall, w.exits)
            ex.append(int(de[b[1], b[0]]))
            deb.append(int((w.debris > 0).sum()))
            risk.append(int((w.risk > 0).sum()))
            tries.append(st["attempts"])
        print(f"단계 {lv}: A-B 거리 평균 {np.mean(ab):4.1f} (최대 {max(ab):2d}) | "
              f"B-출구 {np.mean(ex):4.1f} | 잔해 {np.mean(deb):4.1f} | 위험 칸 {np.mean(risk):4.1f} | "
              f"생성 시도 {np.mean(tries):.2f}")