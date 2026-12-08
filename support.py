"""
support.py - 구조 지원 (담당: ②)

규칙 (문서 6장 + contracts 확정 사항)
- 합류한 생존자(동행·부축)만 요청 가능, 에피소드당 1회, 취소·변경 불가
- 요청 tick + D에 지원팀이 대상의 현재 칸에 나타나고, 그다음 tick에 인계 = 구조 완료
- 인계 대기 중인 생존자는 지원팀 도착 전까지 계속 로봇을 동행, 도착 후에는 제자리
- 인계 전에 대상이 사망하거나 먼저 출구로 구조되면 지원은 종료 (요청 비용은 그대로)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from contracts import SurvivorStatus

if TYPE_CHECKING:
    from env import RescueEnv


@dataclass
class SupportState:
    requested: bool = False
    target: Optional[int] = None
    request_tick: Optional[int] = None
    arrive_tick: Optional[int] = None   # 숨김 (D가 드러나므로 관측에 넣지 않음)
    arrived: bool = False
    finished: bool = False

    def is_handing_over(self, i: int) -> bool:
        return self.arrived and not self.finished and self.target == i


def request(env: "RescueEnv", i: int) -> bool:
    if env.requests_used >= env.cfg.max_requests:
        return False
    s = env.survivors[i]
    if s.status not in (SurvivorStatus.ACCOMPANYING, SurvivorStatus.SUPPORTED):
        return False
    if env.supported == i:
        env.supported = None
    s.status = SurvivorStatus.AWAITING_HANDOFF
    st = env.support
    st.requested = True
    st.target = i
    st.request_tick = env.tick
    st.arrive_tick = env.tick + int(env.world.support_delay)
    env.requests_used += 1
    return True


def advance(env: "RescueEnv") -> list:
    """지원팀 도착·인계 처리. 이번 tick 인계 완료된 생존자 번호 목록을 반환."""
    st = env.support
    if not st.requested or st.finished:
        return []
    s = env.survivors[st.target]
    if s.status != SurvivorStatus.AWAITING_HANDOFF:
        st.finished = True
        return []
    if not st.arrived:
        if env.tick >= st.arrive_tick:
            st.arrived = True
        return []
    if env.tick >= st.arrive_tick + env.cfg.handoff_ticks:
        st.finished = True
        return [st.target]
    return []
