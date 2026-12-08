"""
env.py - 구조 환경 본체 (담당: ②)

Gymnasium 형식의 reset()/step()을 제공한다. 한 step = 1 tick.

step() 내부 처리 순서 (문서 7장)
  1. tick += 1, 위험도·붕괴 갱신 (①.advance_hazards), 붕괴 칸의 생존자 사망·제거 진행도 초기화
  2. 로봇 칸이 붕괴했으면 즉시 terminated (이후 처리 생략)
  3. 로봇 행동 실행 → B 발견·합류 판정 → 생존자 추종
  4. 지원팀 도착·인계
  5. 출구 구조 → 300 tick 중상자 사망 → terminated → 600 tick truncated
  6. 보상, 다음 관측

정책(③)에는 encode_observation(PublicView)만 넘어간다. self.world에는 숨겨진 정보
(risk, survivor_type, support_delay)가 있으므로 정책 코드에서 접근하지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

import movement
import rewards
import support
import tasks
from contracts import (
    DEFAULT_CONFIG, FINAL_STATUSES, GOTO_TO_GOAL, MOVE_ACTIONS, REQUEST_ACTIONS,
    SUPPORT_ACTIONS, SURVIVOR_A, SURVIVOR_B, Action, DeathCause, EnvConfig, Goal,
    MoveOutcome, PublicView, StepInfo, SupportPublic, SurvivorPublic, SurvivorStatus,
    TaskKind, TaskPublic, TerminationReason, goal_position,
)
from generation import GenConfig, generate_scenario, make_fixed_world
from hazards import advance_hazards
from visibility import sense_terrain, visible_cells
from world import SEVERE, World, in_bounds

# ③의 planner.py / observations.py 파일이 있으면 그쪽을, 없으면 fallbacks.py의 임시 구현을 쓴다.
# (파일이 있는데 내부에서 import 오류가 나면 조용히 대체하지 않고 그대로 오류를 낸다)
import importlib.util as _ilu

if _ilu.find_spec("planner") is not None:
    from planner import plan_next_cell
else:
    from fallbacks import plan_next_cell
if _ilu.find_spec("observations") is not None:
    from observations import encode_observation
else:
    from fallbacks import encode_observation
USING_FALLBACK_PLANNER = plan_next_cell.__module__ == "fallbacks"
USING_FALLBACK_OBS = encode_observation.__module__ == "fallbacks"


# ---------------------------------------------------------------------------
# 내부 상태 (②만 변경)
# ---------------------------------------------------------------------------
@dataclass
class SurvivorState:
    pos: tuple
    type: str                           # 숨김
    status: SurvivorStatus
    last_outcome: MoveOutcome = MoveOutcome.NO_CHANCE
    cross_left: int = 0                 # 혼자 추종하며 잔해 칸 위에서 남은 넘기 tick
    cross_origin: Optional[tuple] = None  # 혼자 넘기 시작 전 칸 (부축 이어받기 후 취소 시 복귀)
    death_cause: DeathCause = DeathCause.NONE
    rescue_tick: Optional[int] = None

    @property
    def active(self) -> bool:
        return self.status not in FINAL_STATUSES


@dataclass
class RobotTask:
    kind: TaskKind
    target: tuple
    done: int = 0
    need: int = 0
    origin: Optional[tuple] = None      # 넘기 취소 시 돌아갈 칸


class NavMode:
    NONE = 0
    GOAL = 1                            # 목표 이동(0~2)으로 움직이는 중
    DIRECT = 2                          # 직접 이동(3~10)으로 움직이는 중


class RescueEnv:
    """사용 예
        env = RescueEnv()
        obs, info = env.reset(seed=0)
        obs, reward, terminated, truncated, info = env.step(Action.GOTO_B)

    fixed_map="basic"/"empty"이면 ①의 고정 지도를 쓴다 (디버깅용).
    reset(options={"world": world})로 직접 만든 World를 넣을 수도 있다 (테스트용).
    """

    def __init__(self, config: EnvConfig = DEFAULT_CONFIG, gen_config: GenConfig | None = None,
                 fixed_map: str | None = None, seed: int | None = None,
                 plan_without_debris: bool = False):
        self.cfg = config
        self.plan_without_debris = plan_without_debris
        self.gen_cfg = gen_config or GenConfig(max_tick=config.max_tick)
        self.fixed_map = fixed_map
        self._seed_rng = np.random.default_rng(seed)
        self.world: World | None = None

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None, options: dict | None = None):
        options = options or {}
        if seed is None:
            seed = int(self._seed_rng.integers(0, 2**31 - 1))
        if "world" in options:
            world = options["world"]
        elif self.fixed_map is not None:
            world = make_fixed_world(self.fixed_map, seed=seed, max_tick=self.cfg.max_tick)
        else:
            world = generate_scenario(self.gen_cfg, seed=seed)
        world.rng.reset_move_counters()
        self.world = world

        self.tick = 0
        self.robot_pos = tuple(world.start)
        self.robot_alive = True
        self.robot_moved = False
        a, b = world.survivor_pos
        self.survivors = [
            SurvivorState(pos=tuple(a), type=world.survivor_type[0], status=SurvivorStatus.ACCOMPANYING),
            SurvivorState(pos=tuple(b), type=world.survivor_type[1], status=SurvivorStatus.NOT_JOINED),
        ]
        self.b_discovered = False
        self.supported: Optional[int] = None        # 부축 중인 생존자 번호
        self.task: Optional[RobotTask] = None
        self.removal_progress: dict = {}            # 칸 → 현재 단계 제거 진행 tick (중단해도 보존)
        self.goal = Goal.NONE
        self.nav_mode = NavMode.NONE
        self.last_dir: Optional[tuple] = None
        self.excluded: set = set()                  # 우회 목록
        self.observed_walls: set = set()
        self.support = support.SupportState()
        self.requests_used = 0
        self.termination = TerminationReason.NONE
        self.done = False
        self.episode_return = 0.0

        self._update_b_discovery()
        self._sync_world()
        self.target_cell = None
        self.view = self._build_view()
        info = {"tick": 0, "seed": int(seed), "hidden": self._hidden_info()}
        return encode_observation(self.view), info

    # ------------------------------------------------------------------- step
    def step(self, action):
        if self.world is None or self.done:
            raise RuntimeError("reset()을 먼저 호출하세요 (에피소드가 끝났습니다).")
        action = Action(int(action))
        cfg, world = self.cfg, self.world

        self.tick += 1
        self.robot_moved = False
        for s in self.survivors:
            s.last_outcome = MoveOutcome.NO_CHANCE
        info = StepInfo(tick=self.tick, action=int(action), action_valid=True)
        rescued_now: list = []
        requested_now = False
        b_joined_now = False

        # 1. 위험도·붕괴
        protected = []
        b = self.survivors[SURVIVOR_B]
        if not self.b_discovered and b.active:
            protected.append(b.pos)
        collapsed = set(advance_hazards(world, self.tick, protected))
        info.collapsed_cells = sorted(collapsed)
        for c in sorted(collapsed):
            info.events.append({"type": "debris_created", "cell": c,
                                "after": int(world.debris[c[1], c[0]])})
        for c in collapsed:
            self.removal_progress.pop(c, None)
        for i, s in enumerate(self.survivors):
            if s.active and s.pos in collapsed:
                self._kill(i, DeathCause.COLLAPSE, info)

        # 2. 로봇 사망
        if self.robot_pos in collapsed:
            self.robot_alive = False
            self.termination = TerminationReason.ROBOT_DEAD
        else:
            # 3. 행동 실행
            old_supported = self.supported
            remove_target = self.target_cell
            old_stage = (int(world.debris[remove_target[1], remove_target[0]])
                         if remove_target is not None else 0)
            valid, requested_now = self._execute(action, collapsed)
            info.action_valid = valid
            if requested_now:
                info.events.append({"type": "support_requested", "survivor": self.support.target})
            if old_supported != self.supported:
                info.events.append({"type": "support_transition", "before": old_supported,
                                    "after": self.supported})
            if action == Action.REMOVE and valid and remove_target is not None:
                stage = int(world.debris[remove_target[1], remove_target[0]])
                if stage != old_stage:
                    info.events.append({"type": "debris_removed", "cell": remove_target,
                                        "before": old_stage, "after": stage})
            b_joined_now = self._update_b_discovery()
            if b_joined_now:
                info.events.append({"type": "b_joined"})
            movement.survivors_follow(self)

            # 4. 지원팀
            was_arrived = self.support.arrived
            handed_over = support.advance(self)
            if self.support.arrived and not was_arrived:
                info.events.append({"type": "support_arrived", "survivor": self.support.target})
            for i in handed_over:
                info.events.append({"type": "handoff_rescue", "survivor": i})
            rescued_now += handed_over

            # 5. 구조·시한·종료
            exit_rescues = self._check_exit_rescue()
            for i in exit_rescues:
                info.events.append({"type": "exit_rescue", "survivor": i})
            rescued_now += exit_rescues
            for i in rescued_now:
                self._rescue(i)
            if self.tick == cfg.severe_deadline:
                for i, s in enumerate(self.survivors):
                    if s.active and s.type == SEVERE:
                        self._kill(i, DeathCause.DEADLINE, info)
            if all(not s.active for s in self.survivors):
                self.termination = TerminationReason.ALL_RESOLVED

        terminated = self.termination in (TerminationReason.ROBOT_DEAD, TerminationReason.ALL_RESOLVED)
        truncated = (not terminated) and self.tick >= cfg.max_tick
        if truncated:
            self.termination = TerminationReason.TIME_LIMIT
        self.done = terminated or truncated

        # 6. 보상·관측
        n_rescued = sum(s.status == SurvivorStatus.RESCUED for s in self.survivors)
        reward, terms = rewards.compute_reward(cfg, len(rescued_now), n_rescued, requested_now,
                                               b_joined_now=b_joined_now)
        self.episode_return += reward
        info.reward_terms = terms
        info.rescued_now = list(rescued_now)
        info.termination = self.termination
        info.hidden = self._hidden_info()

        self._sync_world()
        if self.robot_alive:
            self.view = self._build_view()
        obs = encode_observation(self.view)
        return obs, reward, terminated, truncated, info.as_dict()

    # ------------------------------------------------------------- 행동 분기
    def _execute(self, action: Action, collapsed: set) -> tuple:
        """로봇 행동 실행. (유효 여부, 이번 tick 지원 요청 여부)를 반환."""
        # 넘는 중: 넘기(11) = 계속, 원래 칸 방향 직접 이동 = 취소(원래 칸 복귀, 1 tick),
        #          그 외 모든 행동 = 무시 (무효, 1 tick, 잔해 칸 위·진행량 그대로)
        if self.task is not None and self.task.kind == TaskKind.CROSS:
            if action == Action.CROSS:
                return tasks.continue_cross(self), False
            if action in MOVE_ACTIONS and tasks.is_cancel_move(self, action):
                tasks.cancel_cross(self)
                return True, False
            return False, False

        # 제거 작업 표시는 다른 행동을 고르면 내린다 (진행량은 removal_progress에 보존)
        if self.task is not None and action != Action.REMOVE:
            self.task = None

        if action in GOTO_TO_GOAL:
            return movement.goto(self, GOTO_TO_GOAL[action]), False
        if action in MOVE_ACTIONS:
            return movement.direct_move(self, action), False
        if action == Action.CROSS:
            return tasks.start_cross(self), False
        if action == Action.REMOVE:
            return tasks.remove(self, collapsed), False
        if action == Action.DETOUR:
            return tasks.detour(self), False
        if action in SUPPORT_ACTIONS:
            return tasks.start_support(self, SUPPORT_ACTIONS[action]), False
        if action == Action.RELEASE:
            return tasks.release(self), False
        if action in REQUEST_ACTIONS:
            ok = support.request(self, REQUEST_ACTIONS[action])
            return ok, ok
        return True, False              # WAIT

    # ------------------------------------------------------------ 상태 헬퍼
    def _update_b_discovery(self) -> bool:
        b = self.survivors[SURVIVOR_B]
        if b.status != SurvivorStatus.NOT_JOINED:
            return False
        if not self.b_discovered and b.pos in visible_cells(self.world, self.robot_pos):
            self.b_discovered = True
        if b.pos == self.robot_pos:                     # 합류: 같은 칸
            self.b_discovered = True
            b.status = SurvivorStatus.ACCOMPANYING
            return True
        return False

    def _check_exit_rescue(self) -> list:
        out = []
        for i, s in enumerate(self.survivors):
            if s.status in (SurvivorStatus.ACCOMPANYING, SurvivorStatus.SUPPORTED,
                            SurvivorStatus.AWAITING_HANDOFF) \
                    and s.cross_left == 0 and self.world.is_exit(s.pos):
                out.append(i)
        return out

    def _rescue(self, i: int) -> None:
        s = self.survivors[i]
        s.status = SurvivorStatus.RESCUED
        s.rescue_tick = self.tick
        if self.supported == i:
            self.supported = None

    def _kill(self, i: int, cause: DeathCause, info: StepInfo) -> None:
        s = self.survivors[i]
        s.status = SurvivorStatus.DEAD
        s.death_cause = cause
        if self.supported == i:
            self.supported = None
        info.died_now.append((i, cause))

    def _sync_world(self) -> None:
        """world.survivor_pos를 ②의 상태와 맞춘다 (구조·사망한 생존자는 None)."""
        self.world.survivor_pos = [s.pos if s.active else None for s in self.survivors]

    def goal_pos(self, goal: Goal) -> Optional[tuple]:
        b = self.survivors[SURVIVOR_B]
        return goal_position(goal, self.world.exits, b.pos if b.active else None)

    # --------------------------------------------------------------- 공개 정보
    def _build_view(self) -> PublicView:
        vis = set(visible_cells(self.world, self.robot_pos))
        survivors = tuple(
            SurvivorPublic(
                pos=s.pos if s.active else None,
                status=s.status,
                last_outcome=s.last_outcome,
                visible=s.active and s.pos in vis,
            )
            for s in self.survivors
        )
        t = self.task
        task = TaskPublic(t.kind, t.target, t.done, t.need) if t else TaskPublic()
        st = self.support
        view = PublicView(
            tick=self.tick,
            max_tick=self.cfg.max_tick,
            grid_shape=self.world.wall.shape,
            robot_pos=self.robot_pos,
            robot_moved=self.robot_moved,
            exits=tuple(tuple(e) for e in self.world.exits),
            terrain=sense_terrain(self.world, self.robot_pos, self.tick),
            survivors=survivors,
            task=task,
            support=SupportPublic(
                requested=st.requested,
                target=st.target,
                elapsed=(self.tick - st.request_tick) if st.requested else 0,
            ),
            goal=self.goal,
            target_cell=None,
            excluded_cells=frozenset(self.excluded),
        )
        if self.plan_without_debris:
            rx, ry = self.robot_pos
            for row, col in zip(*np.nonzero(view.terrain["wall"])):
                self.observed_walls.add((rx + int(col) - 1, ry + int(row) - 1))
        self.target_cell = self._compute_target_cell(view)
        view.target_cell = self.target_cell
        return view

    def _compute_target_cell(self, view: PublicView) -> Optional[tuple]:
        """넘기·제거·우회가 적용될 칸 = 로봇이 가려던 방향의 칸 (contracts 확정 (2)).
        넘는 중에는 취소하면 돌아갈 원래 칸 (contracts 확정 (3))."""
        if self.task is not None and self.task.kind == TaskKind.CROSS:
            return self.task.origin
        if self.nav_mode == NavMode.GOAL or self.plan_without_debris:
            gp = self.goal_pos(self.goal)
            if gp is None or gp == self.robot_pos:
                return None
            if self.plan_without_debris:
                # Keep the real debris in PPO's view and pass a separate view to A*.
                terrain = {**view.terrain, "debris": np.zeros_like(view.terrain["debris"])}
                view = replace(view, terrain=terrain)
                return plan_next_cell(view, gp, view.excluded_cells, observed_walls=self.observed_walls)
            return plan_next_cell(view, gp, view.excluded_cells)
        if self.nav_mode == NavMode.DIRECT and self.last_dir is not None:
            x, y = self.robot_pos[0] + self.last_dir[0], self.robot_pos[1] + self.last_dir[1]
            if in_bounds(x, y, self.world.wall.shape):
                return (x, y)
        return None

    def _hidden_info(self) -> dict:
        """평가·분석 로그 전용. 정책 입력에 넣지 말 것."""
        return {
            "survivor_type": [s.type for s in self.survivors],
            "survivor_pos": [s.pos for s in self.survivors],
            "survivor_status": [s.status.name for s in self.survivors],
            "support_delay": int(self.world.support_delay),
            "b_discovered": self.b_discovered,
            "robot_alive": self.robot_alive,
            "risk_snapshot": self.world.risk.tolist(),
            "rescue_ticks": [s.rescue_tick for s in self.survivors],
            "death_causes": [s.death_cause.name for s in self.survivors],
        }

    # ----------------------------------------------------------------- 디버그
    def render(self) -> str:
        """텍스트 지도 (R 로봇, A/B 생존자, 1~3 잔해). 디버깅용."""
        from viz import render_ascii

        status = " / ".join(f"{n}:{s.status.name}" for n, s in zip("AB", self.survivors))
        task = self.task.kind.name if self.task else "-"
        head = f"tick={self.tick} goal={self.goal.name} task={task} target={self.target_cell} | {status}"
        return head + "\n" + render_ascii(self.world, self.robot_pos)


__all__ = ["RescueEnv", "SURVIVOR_A", "SURVIVOR_B"]
