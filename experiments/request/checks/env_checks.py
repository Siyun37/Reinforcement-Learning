"""② 환경 규칙 테스트. 작은 고정 지도(7×7)로 규칙 하나씩 확인한다."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from contracts import (  # noqa: E402
    Action, MoveOutcome, SurvivorStatus, TaskKind, TerminationReason, DEFAULT_CONFIG,
)
from env import RescueEnv  # noqa: E402
from generation import from_ascii  # noqa: E402
from rewards import compute_reward  # noqa: E402

A, B = 0, 1

ROOM = [
    "#######",
    "#A....#",
    "#.....#",
    "#.....E",
    "#.....#",
    "#...B.#",
    "#######",
]


def make_env(lines=ROOM, types=("light", "light"), move_u=0.0, delay=40, debris=None):
    """move_u=0.0이면 모든 이동 추첨 성공, 0.99이면 (확률 1.0이 아닌 한) 실패."""
    world = from_ascii(lines, survivor_type=types, support_delay=delay)
    world.rng.move_u[:] = move_u
    for (x, y), stage in (debris or {}).items():
        world.debris[y, x] = stage
    env = RescueEnv()
    env.reset(options={"world": world})
    return env


def step(env, action, n=1):
    out = None
    for _ in range(n):
        out = env.step(action)
    return out


# ------------------------------------------------------------------ 기본
def test_reset_state_and_obs():
    env = make_env()
    obs, info = env.reset(options={"world": env.world})
    assert obs.dtype == np.float32 and obs.ndim == 1
    assert env.robot_pos == (1, 1)
    assert env.survivors[A].status == SurvivorStatus.ACCOMPANYING
    assert env.survivors[B].status == SurvivorStatus.NOT_JOINED
    assert "survivor_type" in info["hidden"]


def test_same_seed_same_trajectory():
    def run(seed):
        env = RescueEnv()
        env.reset(seed=seed)
        rng = np.random.default_rng(123)
        trace = []
        for _ in range(200):
            _, r, te, tr, info = env.step(int(rng.integers(20)))
            trace.append((env.robot_pos, tuple(s.pos for s in env.survivors), r))
            if te or tr:
                break
        return trace
    assert run(7) == run(7)


def test_random_episodes_finish():
    env = RescueEnv(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(10):
        env.reset()
        for _ in range(DEFAULT_CONFIG.max_tick):
            _, _, te, tr, _ = env.step(int(rng.integers(20)))
            if te or tr:
                break
        assert te or tr
        with pytest.raises(RuntimeError):
            env.step(Action.WAIT)


# ------------------------------------------------------------------ 이동
def test_cannot_walk_into_debris():
    env = make_env(debris={(2, 1): 1})
    *_, info = step(env, Action.MOVE_E)
    assert not info["action_valid"] and env.robot_pos == (1, 1)
    assert env.target_cell == (2, 1)


def test_follow_distance_blocks_move():
    env = make_env(move_u=0.99)               # A(경상 0.9)가 항상 실패
    step(env, Action.MOVE_E, 2)
    assert env.robot_pos == (3, 1)
    *_, info = step(env, Action.MOVE_E)
    assert not info["action_valid"] and env.robot_pos == (3, 1), "거리 3이 되는 이동은 막힘"
    assert env.survivors[A].last_outcome == MoveOutcome.FAILED


def test_survivor_follows_even_when_robot_waits():
    env = make_env(move_u=0.99)
    step(env, Action.MOVE_E)
    env.world.rng.move_u[:] = 0.0
    step(env, Action.WAIT)
    assert env.survivors[A].pos == (2, 1)
    assert env.survivors[A].last_outcome == MoveOutcome.SUCCESS
    step(env, Action.WAIT)
    assert env.survivors[A].last_outcome == MoveOutcome.NO_CHANCE, "같은 칸이면 기회 없음"


def test_supported_move_failure_stops_both():
    env = make_env(types=("severe", "light"), move_u=0.99)
    *_, info = step(env, Action.SUPPORT_A)
    assert info["action_valid"] and env.survivors[A].status == SurvivorStatus.SUPPORTED
    step(env, Action.MOVE_E)
    assert env.robot_pos == (1, 1) and env.survivors[A].pos == (1, 1)
    assert env.survivors[A].last_outcome == MoveOutcome.FAILED
    env.world.rng.move_u[:] = 0.0
    step(env, Action.MOVE_E)
    assert env.robot_pos == (2, 1) and env.survivors[A].pos == (2, 1)


def test_join_b_on_same_cell():
    env = make_env()
    env.robot_pos = (3, 5)
    env.survivors[A].pos = (3, 5)
    step(env, Action.MOVE_E)
    assert env.robot_pos == (4, 5)
    assert env.survivors[B].status == SurvivorStatus.ACCOMPANYING


# ------------------------------------------------------------------ 넘기
def test_cross_stage2_takes_1_plus_5_plus_1():
    env = make_env(debris={(2, 1): 2})
    step(env, Action.MOVE_E)                  # 막힘, 대상 칸 지정
    ticks0 = env.tick
    step(env, Action.CROSS)                   # 진입 1 tick
    assert env.robot_pos == (2, 1) and env.task.kind == TaskKind.CROSS
    for k in range(4):
        step(env, Action.CROSS)
        assert env.task is not None
    step(env, Action.CROSS)                   # 5번째 넘기 → 완료
    assert env.task is None and env.robot_pos == (2, 1)
    step(env, Action.MOVE_E)                  # 나가기 1 tick
    assert env.robot_pos == (3, 1)
    assert env.tick - ticks0 == 7


def test_cross_other_actions_ignored():
    env = make_env(debris={(2, 1): 2})
    step(env, Action.MOVE_E)
    step(env, Action.CROSS)                   # 진입
    step(env, Action.CROSS)                   # 진행 1
    assert env.target_cell == (1, 1), "넘는 중 target_cell = 원래 칸"
    for a in (Action.WAIT, Action.MOVE_S, Action.GOTO_EXIT1, Action.REQUEST_A):
        *_, info = step(env, a)
        assert not info["action_valid"], f"{a.name}는 무시"
        assert env.robot_pos == (2, 1) and env.task.done == 1
    step(env, Action.CROSS, 4)                # 남은 4 tick
    assert env.task is None and env.robot_pos == (2, 1)


def test_cross_cancel_only_toward_origin():
    env = make_env(debris={(2, 1): 1})
    step(env, Action.MOVE_E)
    step(env, Action.CROSS)
    assert env.robot_pos == (2, 1)
    *_, info = step(env, Action.MOVE_W)       # 원래 칸 (1,1) 방향 = 취소
    assert info["action_valid"]
    assert env.robot_pos == (1, 1) and env.task is None


def test_cannot_cross_stage3():
    env = make_env(debris={(2, 1): 3})
    step(env, Action.MOVE_E)
    *_, info = step(env, Action.CROSS)
    assert not info["action_valid"] and env.robot_pos == (1, 1)


# ------------------------------------------------------------------ 제거
def test_remove_stage2_then_stage1_and_progress_kept():
    env = make_env(debris={(2, 1): 2})
    step(env, Action.MOVE_E)
    step(env, Action.REMOVE)                  # 2→1: 2 tick 중 1
    step(env, Action.WAIT)                    # 중단 (진행량 보존)
    step(env, Action.REMOVE)                  # 2 tick 완료
    assert env.world.debris[1, 2] == 1
    step(env, Action.REMOVE, 3)               # 1→0: 3 tick
    assert env.world.debris[1, 2] == 0
    step(env, Action.MOVE_E)
    assert env.robot_pos == (2, 1)


def test_remove_diagonal_invalid_and_not_while_supporting():
    env = make_env(debris={(2, 2): 1, (2, 1): 1})
    step(env, Action.MOVE_SE)
    *_, info = step(env, Action.REMOVE)
    assert not info["action_valid"], "대각선 잔해는 제거 불가"
    step(env, Action.SUPPORT_A)
    step(env, Action.MOVE_E)                  # 대상 칸 (2,1)
    *_, info = step(env, Action.REMOVE)
    assert not info["action_valid"], "부축 중 제거 불가"


def test_detour_marks_cell():
    env = make_env(debris={(2, 1): 1})
    step(env, Action.MOVE_E)
    *_, info = step(env, Action.DETOUR)
    assert info["action_valid"] and (2, 1) in env.excluded


# ------------------------------------------------------------------ 지원·구조·종료
def test_support_request_and_handoff():
    env = make_env(delay=5)
    _, r, *_ = step(env, Action.REQUEST_A)
    assert env.survivors[A].status == SurvivorStatus.AWAITING_HANDOFF
    assert r == pytest.approx(-1 - 1 / 300)
    *_, info = step(env, Action.REQUEST_B)
    assert not info["action_valid"], "요청은 1회, 합류 전 B는 불가"
    step(env, Action.WAIT, 3)                 # tick 5
    assert not env.support.arrived
    step(env, Action.WAIT)                    # tick 6 = 요청 tick 1 + D 5 → 도착
    assert env.support.arrived and env.survivors[A].status == SurvivorStatus.AWAITING_HANDOFF
    _, r, *_ = step(env, Action.WAIT)         # tick 7: 도착 다음 tick 인계
    assert env.survivors[A].status == SurvivorStatus.RESCUED
    assert r == pytest.approx(10 - 1 / 300)


def test_rescue_at_exit():
    lines = list(ROOM)
    lines[1] = "#.....#"
    lines[3] = "#....AE"
    env = make_env(lines)
    _, r, te, *_ = step(env, Action.MOVE_E)
    assert env.survivors[A].status == SurvivorStatus.RESCUED
    assert r == pytest.approx(10 - 1 / 300) and not te


def test_severe_deadline_kills_unrescued():
    env = make_env(types=("light", "severe"))
    for _ in range(DEFAULT_CONFIG.severe_deadline - 1):
        step(env, Action.WAIT)
    assert env.survivors[B].status == SurvivorStatus.NOT_JOINED
    step(env, Action.WAIT)
    assert env.survivors[B].status == SurvivorStatus.DEAD
    assert env.survivors[A].status == SurvivorStatus.ACCOMPANYING


def test_robot_dies_when_its_cell_collapses():
    env = make_env()
    env.world.risk[1, 1] = 3
    env.world.risk3_timer[1, 1] = 14
    _, r, te, tr, info = step(env, Action.MOVE_E)
    assert te and info["termination"] == TerminationReason.ROBOT_DEAD.name
    assert env.robot_pos == (1, 1), "사망 tick에는 행동을 실행하지 않음"


def test_truncated_at_max_tick():
    env = make_env()
    for _ in range(DEFAULT_CONFIG.max_tick - 1):
        _, _, te, tr, _ = step(env, Action.WAIT)
        assert not (te or tr)
    _, _, te, tr, info = step(env, Action.WAIT)
    assert tr and not te and info["termination"] == "TIME_LIMIT"


def test_reward_terms():
    r, t = compute_reward(DEFAULT_CONFIG, 1, 2, False)
    assert t["rescue"] == 10 and t["bonus"] == 10
    r, t = compute_reward(DEFAULT_CONFIG, 1, 1, True)
    assert t["bonus"] == 0 and t["request"] == -1


def test_support_inherits_survivor_crossing():
    """로봇이 넘기를 끝낸 잔해 칸 위에서, 혼자 넘는 중인 생존자를 부축하면 남은 넘기를 이어받는다."""
    env = make_env(types=("severe", "light"), move_u=0.99, debris={(2, 1): 2})
    step(env, Action.MOVE_E)                  # 대상 칸 지정
    step(env, Action.CROSS, 6)                # 진입 + 넘기 5 → 완료, 로봇은 (2,1) 위
    assert env.task is None and env.robot_pos == (2, 1)
    a = env.survivors[A]
    assert a.pos == (1, 1)
    env.world.rng.move_u[:] = 0.0
    step(env, Action.WAIT)                    # A 혼자 진입 (남은 넘기 5)
    assert a.pos == (2, 1) and a.cross_left == 5
    step(env, Action.WAIT)                    # A 넘는 중 (남은 4)
    assert a.cross_left == 4
    *_, info = step(env, Action.SUPPORT_A)    # 부축 전환 1 tick, 남은 4 이어받기
    assert info["action_valid"] and a.status == SurvivorStatus.SUPPORTED
    assert env.task.kind == TaskKind.CROSS and env.task.need == 4 and env.task.done == 0
    assert env.target_cell == (1, 1), "취소 방향 = A가 들어오기 전 칸"
    step(env, Action.CROSS, 4)
    assert env.task is None
    step(env, Action.MOVE_E)
    assert env.robot_pos == (3, 1) and a.pos == (3, 1)


def test_cannot_support_while_robot_crossing():
    env = make_env(debris={(2, 1): 2})
    step(env, Action.MOVE_E)
    step(env, Action.CROSS)                   # 로봇 진입, A는 (1,1)
    env.survivors[A].pos = (2, 1)
    *_, info = step(env, Action.SUPPORT_A)
    assert not info["action_valid"], "로봇이 넘는 중에는 무시"


def test_inherited_crossing_can_cancel_back():
    env = make_env(types=("severe", "light"), move_u=0.99, debris={(2, 1): 2})
    step(env, Action.MOVE_E)
    step(env, Action.CROSS, 6)
    env.world.rng.move_u[:] = 0.0
    step(env, Action.WAIT)                    # A 진입 ((1,1) → (2,1))
    step(env, Action.SUPPORT_A)
    *_, info = step(env, Action.MOVE_W)       # 뒤로 가기 = 취소
    assert info["action_valid"] and env.task is None
    assert env.robot_pos == (1, 1) and env.survivors[A].pos == (1, 1)
    assert env.survivors[A].status == SurvivorStatus.SUPPORTED
