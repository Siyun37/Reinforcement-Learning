"""
contracts.py - 세 모듈이 공유하는 규격 (관리: ②)

여기에는 행동 번호, 상태 enum, 규칙 상수, 모듈 사이에 주고받는 자료 형식만 둔다.
로직은 넣지 않는다. ①·②·③ 누구든 import해도 순환 참조가 생기지 않도록
world.py 외에는 아무것도 import하지 않는다.

수정 규칙
- 처음 내용은 셋이 합의한다. 이후 수정은 ②가 한다.
- 행동 번호·enum 값·PublicView 필드를 바꾸면 ③의 관측 인코더와 학습된 모델이 깨진다.
  바꿀 때는 반드시 팀에 알린다.
- "[미정]" 표시는 팀 합의 전 ②의 제안값이다.

좌표: (x, y), x는 오른쪽·y는 아래쪽. 배열은 grid[y, x]. 시간 단위는 모두 tick.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np

from world import (  # noqa: F401  (재노출 — 정의는 world.py 한 곳에만)
    CROSS_EXTRA_TICKS, CROSS_TICKS, DIRS, ENTER_TICKS, ORTHO_DIRS, SURVIVOR_A, SURVIVOR_B,
    cell_entry_cost,
)

Pos = tuple  # (x, y)

N_SURVIVORS = 2
SURVIVOR_NAMES = ("A", "B")


# ===========================================================================
# 1. 행동 (문서 5장, 총 20개)
# ===========================================================================
class Action(IntEnum):
    GOTO_B = 0          # 목표 이동: B
    GOTO_EXIT1 = 1      # 목표 이동: 출구 1 (world.exits[0])
    GOTO_EXIT2 = 2      # 목표 이동: 출구 2 (world.exits[1])
    MOVE_N = 3          # 8방향 직접 이동 (world.DIRS 순서와 동일)
    MOVE_NE = 4
    MOVE_E = 5
    MOVE_SE = 6
    MOVE_S = 7
    MOVE_SW = 8
    MOVE_W = 9
    MOVE_NW = 10
    CROSS = 11          # 대상 잔해 넘기 (시작 또는 계속)
    REMOVE = 12         # 대상 잔해 제거 (시작 또는 계속)
    DETOUR = 13         # 대상 잔해 우회 (우회 목록에 추가)
    SUPPORT_A = 14      # 부축 시작: A
    SUPPORT_B = 15      # 부축 시작: B
    RELEASE = 16        # 부축 내려놓기
    REQUEST_A = 17      # 지원 요청: A
    REQUEST_B = 18      # 지원 요청: B
    WAIT = 19           # 대기


N_ACTIONS = len(Action)
GOTO_ACTIONS = (Action.GOTO_B, Action.GOTO_EXIT1, Action.GOTO_EXIT2)
MOVE_ACTIONS = tuple(Action(Action.MOVE_N + i) for i in range(8))
ACTION_TO_DIR = {Action(Action.MOVE_N + i): DIRS[i] for i in range(8)}
SUPPORT_ACTIONS = {Action.SUPPORT_A: SURVIVOR_A, Action.SUPPORT_B: SURVIVOR_B}
REQUEST_ACTIONS = {Action.REQUEST_A: SURVIVOR_A, Action.REQUEST_B: SURVIVOR_B}


class Goal(IntEnum):
    """로봇의 현재 이동 목표. 목표 이동 행동(0~2)을 고르면 설정된다."""
    NONE = 0
    B = 1
    EXIT1 = 2
    EXIT2 = 3


GOTO_TO_GOAL = {Action.GOTO_B: Goal.B, Action.GOTO_EXIT1: Goal.EXIT1, Action.GOTO_EXIT2: Goal.EXIT2}


# ===========================================================================
# 2. 상태 enum
# ===========================================================================
class SurvivorStatus(IntEnum):
    """관측의 생존자별 one-hot 순서와 같다."""
    NOT_JOINED = 0      # 미합류 (B의 초기 상태, 제자리 대기)
    ACCOMPANYING = 1    # 동행 (로봇을 추종)
    SUPPORTED = 2       # 부축 중
    AWAITING_HANDOFF = 3  # 지원 요청 후 인계 대기
    RESCUED = 4         # 구조 완료 (출구 도착 또는 인계 완료)
    DEAD = 5            # 사망


ACTIVE_STATUSES = (SurvivorStatus.NOT_JOINED, SurvivorStatus.ACCOMPANYING,
                   SurvivorStatus.SUPPORTED, SurvivorStatus.AWAITING_HANDOFF)
FINAL_STATUSES = (SurvivorStatus.RESCUED, SurvivorStatus.DEAD)


class MoveOutcome(IntEnum):
    """직전 tick 생존자 이동 결과. 관측 one-hot 순서와 같다."""
    NO_CHANCE = 0       # 이동 기회 없음
    FAILED = 1          # 시도했지만 실패
    SUCCESS = 2         # 시도해서 성공


class TaskKind(IntEnum):
    """로봇이 진행 중인 여러 tick짜리 작업."""
    NONE = 0
    CROSS = 1           # 잔해 넘기
    REMOVE = 2          # 잔해 제거
    TRANSITION = 3      # 부축 시작/내려놓기 전환 (1 tick)


class TerminationReason(IntEnum):
    NONE = 0            # 진행 중
    ROBOT_DEAD = 1      # terminated: 로봇 칸 붕괴
    ALL_RESOLVED = 2    # terminated: 남은 생존자 모두 구조 또는 사망
    TIME_LIMIT = 3      # truncated: 600 tick


class DeathCause(IntEnum):
    NONE = 0
    COLLAPSE = 1        # 생존자 칸 붕괴
    DEADLINE = 2        # 미구조 중상자 300 tick 시한


# ===========================================================================
# 3. 규칙 상수 (문서 1~8장). 값을 바꾸려면 EnvConfig를 넘긴다.
# ===========================================================================
@dataclass(frozen=True)
class EnvConfig:
    # 시간
    max_tick: int = 600                 # truncated
    severe_deadline: int = 300          # 미구조 중상자 사망 시각

    # 생존자 이동 확률: (부축 없이 추종, 직접 부축)
    move_prob_light: tuple = (0.9, 1.0)
    move_prob_severe: tuple = (0.2, 0.6)
    max_follow_distance: int = 2        # 동행 생존자와 로봇의 체비쇼프 거리 상한

    # 잔해 (넘기 시간은 world.ENTER_TICKS / CROSS_EXTRA_TICKS를 사용)
    remove_ticks: tuple = (0, 3, 2, 4)  # index = 현재 단계: 1→0 3, 2→1 2, 3→2 4
    transition_ticks: int = 1           # 부축 시작·내려놓기

    # 지원
    max_requests: int = 1
    handoff_ticks: int = 1              # 도착 다음 tick에 인계 완료

    # 보상
    rescue_reward: float = 10.0
    both_rescued_bonus: float = 10.0
    time_cost_per_tick: float = 1.0 / 300.0
    request_cost: float = 1.0
    gamma: float = 0.999                # 학습 쪽 참고값 (env는 사용하지 않음)
    b_join_reward: float = 0.0          # 학습 실험용 최초 합류 보상

    def move_prob(self, survivor_type: str, supported: bool) -> float:
        probs = self.move_prob_severe if survivor_type == "severe" else self.move_prob_light
        return probs[1] if supported else probs[0]


DEFAULT_CONFIG = EnvConfig()


# ===========================================================================
# 4. [미정] 팀 합의가 필요한 규칙 — ②의 제안
# ===========================================================================
# (1) 합류: B와 로봇이 같은 칸에 있으면 NOT_JOINED → ACCOMPANYING (행동 없이 자동, 0 tick)
#
# (2) [확정 - ③ 확인 필요] 대상 잔해 (행동 11 넘기 / 12 제거 / 13 우회가 적용되는 칸)
#     = PublicView.target_cell. 3×3에 잔해가 여러 칸 보여도 "가려던 방향의 칸" 하나만 대상
#     - 목표가 있으면: A*(③ plan_next_cell)가 제안한 다음 칸
#     - 목표가 없으면: 마지막 직접 이동 방향의 칸
#     - 넘기: 대상 칸이 1·2단계 잔해이고 로봇에서 이동 가능할 때만
#     - 제거: 대상 칸이 로봇의 상하좌우일 때만 (대각선이면 무효 → 1 tick 소비)
#     - 우회: 대상 칸이 잔해일 때만
#
# (3) [확정] 넘기 시간 계산과 넘는 중 위치
#     - 잔해 칸 앞에서 넘기(11)를 고르면: 진입 1 tick → 그 칸 위에서 넘기 (1단계 2, 2단계 5 tick)
#       → 다음 칸으로 나갈 때 일반 이동 1 tick.  예) 2단계: 1 + 5 + 1 = 7 tick
#     - 잔해 칸으로 일반 이동(3~10, 목표 이동)을 하는 것은 무효 (넘기를 골라야 진입)
#     - 진입한 순간부터 로봇 위치 = 잔해 칸 (붕괴 사망 판정·3×3 시야 모두 잔해 칸 기준)
#     - 넘는 중 처리:
#         넘기(11)                    → 진행 +1
#         원래 칸 방향 직접 이동(3~10) → 취소: 원래 칸으로 복귀 (1 tick), 진행량 버림
#         그 외 모든 행동              → 무시: 무효(1 tick), 잔해 칸 위 그대로, 진행량 유지
#     - 넘는 중 PublicView.target_cell = 원래 칸 (정책이 취소 방향을 알 수 있도록)
#     - 경로 비용(칸에 들어가는 비용): 통로 1, 1단계 1+2=3, 2단계 1+5=6, 3단계 통과 불가
#       (나오는 1 tick은 다음 칸의 진입 비용으로 세므로 따로 더하지 않는다)
#     - 상수 정의: world.ENTER_TICKS, world.CROSS_EXTRA_TICKS, world.CROSS_TICKS, world.cell_entry_cost
#
# (4) 로봇이 이동하지 않은 tick(대기·제거·막힘 등)에도 동행 생존자는 로봇 칸을 향해
#     이동을 시도한다(같은 칸이면 이동 기회 없음). 부축 중인 생존자는 로봇과 함께만 움직인다.
#
# (5) 부축 중에는 제거 불가(먼저 내려놓기), 넘기는 가능(부축 대상의 확률로 함께 성공/실패).
#     부축 시작 조건: 동행 상태 + 로봇과 같은 칸 + 로봇이 넘는 중이 아님, 한 번에 1명.
#     [확정] 생존자가 혼자 잔해를 넘는 중에 부축을 시작하면, 남은 넘기 tick을 로봇이
#     함께 넘는 작업으로 이어받는다. 부축 전환 1 tick은 시간에 포함되지만 넘기 진행은 없음.
#     취소(뒤로 가기) 가능: 돌아갈 칸 = 생존자가 그 잔해에 들어오기 전 칸, target_cell도 그 칸.
#
# (6) 지원 요청 후 인계 대기 중인 생존자는 계속 로봇을 동행한다. 지원팀은 D tick 뒤
#     그 시점의 생존자 칸에 나타나고, 다음 tick에 인계(구조 완료).
#
# (7) 관측의 3×3 "지원팀" 채널은 두지 않는다 (11채널 × 9칸 = 99차원).
JOIN_RULE = "same_cell"
CANCEL_CROSS_RULE = "back_to_origin"    # 넘기 취소 시 원래 칸으로만 복귀


# ===========================================================================
# 5. 모듈 간 자료 형식
# ===========================================================================
@dataclass
class SurvivorPublic:
    """정책에 공개되는 생존자 정보. 유형(경상/중상)은 절대 넣지 않는다."""
    pos: Optional[Pos]              # 구조·사망 후에는 None
    status: SurvivorStatus
    last_outcome: MoveOutcome       # 직전 tick 이동 결과
    visible: bool                   # 현재 로봇 3×3 시야 안에 있는지


@dataclass
class TaskPublic:
    kind: TaskKind = TaskKind.NONE
    target: Optional[Pos] = None
    done_ticks: int = 0
    need_ticks: int = 0

    @property
    def progress(self) -> float:
        return self.done_ticks / self.need_ticks if self.need_ticks > 0 else 0.0


@dataclass
class SupportPublic:
    requested: bool = False
    target: Optional[int] = None    # SURVIVOR_A / SURVIVOR_B
    elapsed: int = 0                # 요청 후 경과 tick (도착 예정 시각 D는 비공개)


@dataclass
class PublicView:
    """정책·A*에 넘기는 공개 정보 전체. ②가 매 tick 만든다.

    포함하면 안 되는 것: world.risk, world.risk3_timer, world.survivor_type,
    world.support_delay(D), 3×3 밖의 잔해·벽, 붕괴 예정 정보.
    """
    tick: int
    max_tick: int
    grid_shape: tuple               # (H, W) — 좌표 정규화용
    robot_pos: Pos
    robot_moved: bool               # 직전 tick에 로봇이 실제로 칸을 옮겼는지
    exits: tuple                    # (exit1, exit2)
    terrain: dict                   # ① sense_terrain() 결과 그대로 (각 (3, 3) 배열)
    survivors: tuple                # (SurvivorPublic A, SurvivorPublic B)
    task: TaskPublic
    support: SupportPublic
    goal: Goal
    target_cell: Optional[Pos]      # 넘기·제거·우회가 적용될 칸, 넘는 중에는 원래 칸 (4장 (2)(3))
    excluded_cells: frozenset       # 우회 목록 (A*에서 통과 불가로 취급)


@dataclass
class StepInfo:
    """env.step()이 info로 돌려주는 값. 로그 항목 이름도 이것을 따른다.

    hidden 아래의 값은 평가·분석 로그 전용이다. 정책 입력에 넣지 않는다.
    """
    tick: int
    action: int
    action_valid: bool
    termination: TerminationReason = TerminationReason.NONE
    reward_terms: dict = field(default_factory=dict)
    collapsed_cells: list = field(default_factory=list)
    rescued_now: list = field(default_factory=list)     # 이번 tick 구조된 생존자 번호
    died_now: list = field(default_factory=list)        # [(생존자 번호, DeathCause)]
    hidden: dict = field(default_factory=dict)          # {"survivor_type", "risk_snapshot", ...}
    events: list = field(default_factory=list)         # 분석 전용 이벤트, 정책 입력에서 제외

    def as_dict(self) -> dict:
        return {
            "tick": self.tick,
            "action": self.action,
            "action_valid": self.action_valid,
            "termination": self.termination.name,
            "reward_terms": dict(self.reward_terms),
            "collapsed_cells": list(self.collapsed_cells),
            "rescued_now": list(self.rescued_now),
            "died_now": [(s, c.name) for s, c in self.died_now],
            "hidden": dict(self.hidden),
            "events": list(self.events),
        }


# ===========================================================================
# 6. 모듈 간 함수 시그니처 (구현은 각 담당 파일)
# ===========================================================================
# ①  generation.generate_scenario(config, seed) -> World
#    hazards.advance_hazards(world, tick, protected_cells) -> list[Pos]   # 이번 tick 붕괴 칸
#    visibility.sense_terrain(world, robot_pos, tick) -> dict             # PublicView.terrain
#    visibility.visible_cells(world, robot_pos) -> list[Pos]              # B 발견 판정
#    world.next_survivor_cell(world, survivor_pos, robot_pos) -> Pos | None
#    world.can_move(world, pos, dir) -> bool                              # 벽·모서리만
#    world.lower_debris(world, pos) -> int
#
# ③  planner.plan_next_cell(view: PublicView, goal_pos: Pos, excluded_cells) -> Pos | None
#    observations.encode_observation(view: PublicView) -> np.ndarray (float32, 고정 길이)
#
# ②  env.reset(seed=None, options=None) -> (obs, info)
#    env.step(action) -> (obs, reward, terminated, truncated, info)


def goal_position(goal: Goal, view_or_exits, b_pos: Optional[Pos] = None) -> Optional[Pos]:
    """Goal을 좌표로 바꾼다. view_or_exits는 PublicView 또는 (exit1, exit2)."""
    if isinstance(view_or_exits, PublicView):
        exits = view_or_exits.exits
        b_pos = view_or_exits.survivors[SURVIVOR_B].pos
    else:
        exits = view_or_exits
    if goal == Goal.B:
        return b_pos
    if goal == Goal.EXIT1:
        return tuple(exits[0])
    if goal == Goal.EXIT2:
        return tuple(exits[1])
    return None


OBS_DTYPE = np.float32
