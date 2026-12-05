"""
tasks.py - 넘기·제거·우회·부축 (담당: ②)

대상 칸은 env.target_cell = 직전 관측에서 정책이 본 "가려던 방향의 칸" (contracts 확정 (2))

넘기 (contracts 확정 (3))
- 시작: target_cell이 인접한 1·2단계 잔해일 때. 진입 1 tick (부축 중이면 대상 확률로 추첨)
- 진입 후 매 tick 넘기(11)를 고르면 진행. CROSS_EXTRA_TICKS(1단계 2, 2단계 5)를 채우면 완료
- 넘는 중 원래 칸 방향 직접 이동 = 취소 → 원래 칸으로 복귀 (1 tick), 진행량 버림
- 넘는 중 그 밖의 행동 = 무시 (무효, 1 tick, 잔해 칸 위에 그대로, 진행량 유지)

제거
- target_cell이 상하좌우 칸이고 잔해가 있을 때. 부축 중에는 불가
- 진행량은 칸별로 보존 (중단 가능). 완료 시 ① lower_debris로 한 단계 낮추고 진행량 0
- 이번 tick에 그 칸이 붕괴했으면 진행량 0으로 초기화되고 이번 tick에는 진행하지 않음
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from contracts import CROSS_EXTRA_TICKS, MoveOutcome, SurvivorStatus, TaskKind
from movement import follow_distance_ok, move_robot_to, roll_supported
from world import can_move, chebyshev, lower_debris, manhattan

if TYPE_CHECKING:
    from env import RescueEnv


# ------------------------------------------------------------------- 넘기
def start_cross(env: "RescueEnv") -> bool:
    from env import RobotTask

    t = env.target_cell
    if t is None or chebyshev(t, env.robot_pos) != 1:
        return False
    d = (t[0] - env.robot_pos[0], t[1] - env.robot_pos[1])
    stage = int(env.world.debris[t[1], t[0]])
    if stage not in CROSS_EXTRA_TICKS or not can_move(env.world, env.robot_pos, d):
        return False
    if not follow_distance_ok(env, t):
        return False
    env.excluded.discard(t)
    if not roll_supported(env):
        return True                     # 부축 대상과 함께 진입 실패, 1 tick 소비
    origin = env.robot_pos
    move_robot_to(env, t)
    env.task = RobotTask(TaskKind.CROSS, target=t, done=0, need=CROSS_EXTRA_TICKS[stage], origin=origin)
    return True


def continue_cross(env: "RescueEnv") -> bool:
    task = env.task
    task.done += 1
    if task.done >= task.need:
        env.task = None                 # 넘기 완료. 로봇은 잔해 칸 위, 다음 이동은 일반 1 tick
    return True


def is_cancel_move(env: "RescueEnv", action) -> bool:
    """넘는 중 원래 칸 방향으로의 직접 이동(= 취소)인지."""
    from contracts import ACTION_TO_DIR

    o = env.task.origin
    if o is None:
        return False
    return ACTION_TO_DIR[action] == (o[0] - env.robot_pos[0], o[1] - env.robot_pos[1])


def cancel_cross(env: "RescueEnv") -> None:
    origin = env.task.origin
    env.task = None
    move_robot_to(env, origin)
    if env.supported is not None:
        env.survivors[env.supported].last_outcome = MoveOutcome.SUCCESS


# ------------------------------------------------------------------- 제거
def remove(env: "RescueEnv", collapsed: set) -> bool:
    from env import RobotTask

    if env.supported is not None:
        return False
    t = env.target_cell
    if t is None or manhattan(t, env.robot_pos) != 1:
        return False
    stage = int(env.world.debris[t[1], t[0]])
    if stage == 0:
        return False
    env.excluded.discard(t)
    need = env.cfg.remove_ticks[stage]
    if t in collapsed:                  # 붕괴로 초기화된 tick에는 진행하지 않음
        env.task = RobotTask(TaskKind.REMOVE, target=t, done=0, need=need)
        return True
    done = env.removal_progress.get(t, 0) + 1
    if done >= need:
        lower_debris(env.world, t)
        env.removal_progress.pop(t, None)
        env.task = None
    else:
        env.removal_progress[t] = done
        env.task = RobotTask(TaskKind.REMOVE, target=t, done=done, need=need)
    return True


# ------------------------------------------------------------------- 우회
def detour(env: "RescueEnv") -> bool:
    t = env.target_cell
    if t is None or env.world.debris[t[1], t[0]] == 0:
        return False
    env.excluded.add(t)
    return True


# ------------------------------------------------------------------- 부축
def start_support(env: "RescueEnv", i: int) -> bool:
    """같은 칸의 동행 생존자를 부축 (전환 1 tick, 그동안 이동·넘기 진행 없음).

    생존자가 혼자 잔해를 넘는 중이면, 남은 넘기 tick을 로봇이 함께 넘는 작업으로 이어받는다.
    취소 시 돌아갈 칸 = 생존자가 그 잔해에 들어오기 전 칸 (로봇·생존자 함께 복귀).
    """
    from env import RobotTask

    s = env.survivors[i]
    if env.supported is not None or env.task is not None:
        return False
    if s.status != SurvivorStatus.ACCOMPANYING or s.pos != env.robot_pos:
        return False
    s.status = SurvivorStatus.SUPPORTED
    env.supported = i
    if s.cross_left > 0:
        env.task = RobotTask(TaskKind.CROSS, target=env.robot_pos, done=0, need=s.cross_left,
                             origin=s.cross_origin)
        s.cross_left = 0
        s.cross_origin = None
    return True


def release(env: "RescueEnv") -> bool:
    i = env.supported
    if i is None:
        return False
    env.survivors[i].status = SurvivorStatus.ACCOMPANYING
    env.supported = None
    return True
