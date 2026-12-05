"""
movement.py - 로봇 이동과 생존자 추종 (담당: ②)

규칙 (문서 2장 + contracts 확정 사항)
- 8방향, 한 칸 1 tick. 벽·대각선 모서리는 ① world.can_move
- 잔해 칸(1단계 이상)으로는 일반 이동 불가 → 넘기(11)로만 진입 (tasks.py)
- 동행 거리: 동행 생존자와 체비쇼프 거리가 2를 넘게 되는 이동은 실행 전에 막는다 (무효, 1 tick)
- 부축 중이면 부축 대상 확률로 이동 추첨, 실패하면 로봇과 대상 모두 제자리
- 로봇이 먼저 움직이고, 동행 생존자는 로봇의 현재 칸을 향해 ① next_survivor_cell로 이동
  (로봇이 멈춰 있어도 시도, 같은 칸이면 기회 없음)
- 생존자가 1·2단계 잔해 칸에 들어갈 때 1번 추첨, 성공하면 그 칸 위에서 넘기 tick 동안 머문다
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from contracts import (
    ACTION_TO_DIR, CROSS_EXTRA_TICKS, Action, Goal, MoveOutcome, SurvivorStatus,
)
from world import DEBRIS_IMPASSABLE, can_move, chebyshev, next_survivor_cell

if TYPE_CHECKING:
    from env import RescueEnv

FOLLOWING = (SurvivorStatus.ACCOMPANYING, SurvivorStatus.AWAITING_HANDOFF)


def follow_distance_ok(env: "RescueEnv", dest: tuple) -> bool:
    """로봇이 dest로 가도 동행 생존자와의 거리 제약을 지키는지."""
    limit = env.cfg.max_follow_distance
    for i, s in enumerate(env.survivors):
        if s.status not in FOLLOWING or env.support.is_handing_over(i):
            continue
        old = chebyshev(s.pos, env.robot_pos)
        new = chebyshev(s.pos, dest)
        if new > limit and new > old:
            return False
    return True


def roll_supported(env: "RescueEnv") -> bool:
    """부축 중이면 부축 대상의 이동을 추첨해 결과를 기록. 부축이 없으면 항상 True."""
    i = env.supported
    if i is None:
        return True
    s = env.survivors[i]
    ok = env.world.rng.next_move_u(i) < env.cfg.move_prob(s.type, supported=True)
    s.last_outcome = MoveOutcome.SUCCESS if ok else MoveOutcome.FAILED
    return ok


def move_robot_to(env: "RescueEnv", dest: tuple) -> None:
    env.robot_pos = dest
    env.robot_moved = True
    if env.supported is not None:
        env.survivors[env.supported].pos = dest


def try_step(env: "RescueEnv", d: tuple) -> bool:
    """로봇을 d 방향으로 한 칸 옮긴다. 규칙상 불가능하면 False(무효)."""
    x, y = env.robot_pos
    dest = (x + d[0], y + d[1])
    if not can_move(env.world, env.robot_pos, d):
        return False
    if env.world.debris[dest[1], dest[0]] > 0:
        return False
    if not follow_distance_ok(env, dest):
        return False
    if roll_supported(env):
        move_robot_to(env, dest)
    return True                         # 부축 실패도 "유효한 시도"


def direct_move(env: "RescueEnv", action: Action) -> bool:
    from env import NavMode

    d = ACTION_TO_DIR[action]
    env.nav_mode = NavMode.DIRECT
    env.last_dir = d
    return try_step(env, d)


def goto(env: "RescueEnv", goal: Goal) -> bool:
    """목표를 설정하고 A*가 제안한 다음 칸으로 한 칸 이동."""
    from env import NavMode, plan_next_cell

    if goal != env.goal:
        env.excluded.clear()            # 목표를 바꾸면 우회 목록 해제
    env.goal = goal
    env.nav_mode = NavMode.GOAL
    gp = env.goal_pos(goal)
    if gp is None or gp == env.robot_pos:
        return False
    view = env._build_view()            # 이번 tick 지형 기준으로 다시 계획
    nxt = plan_next_cell(view, gp, frozenset(env.excluded))
    if nxt is None:
        return False
    d = (nxt[0] - env.robot_pos[0], nxt[1] - env.robot_pos[1])
    if max(abs(d[0]), abs(d[1])) != 1:
        return False
    return try_step(env, d)            # 다음 칸이 잔해면 무효 → 넘기·제거·우회를 고르게 함


def survivors_follow(env: "RescueEnv") -> None:
    """동행·인계 대기 생존자가 로봇을 향해 한 칸 이동을 시도한다."""
    world = env.world
    for i, s in enumerate(env.survivors):
        if s.status not in FOLLOWING or env.support.is_handing_over(i):
            continue
        if s.cross_left > 0:            # 잔해 칸 위에서 넘는 중: 추첨 없이 진행
            s.cross_left -= 1
            continue
        if s.pos == env.robot_pos:
            continue
        nxt = next_survivor_cell(world, s.pos, env.robot_pos)
        if nxt is None or nxt == s.pos:
            continue
        stage = int(world.debris[nxt[1], nxt[0]])
        if stage >= DEBRIS_IMPASSABLE:
            continue
        ok = world.rng.next_move_u(i) < env.cfg.move_prob(s.type, supported=False)
        s.last_outcome = MoveOutcome.SUCCESS if ok else MoveOutcome.FAILED
        if ok:
            s.cross_origin = s.pos
            s.pos = nxt
            s.cross_left = CROSS_EXTRA_TICKS.get(stage, 0)
