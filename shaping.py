"""
shaping.py - 보조 보상 (potential-based reward shaping) (담당: ①, 적용: ②)

문서 8장 "학습이 되지 않으면 보조 보상 추가"에 해당한다.

원리
    F = γ_s·Φ(s') − Φ(s)   를 원래 보상에 더한다.
    Φ가 상태만의 함수이면 최적 정책은 (거의) 바뀌지 않는다 (Ng, Harada & Russell, 1999).
    "목표에 가까워질수록 Φ가 커지게" 만들면, 멀리 있는 구조 보상까지 가는 길을 학습하기 쉬워진다.

    γ_s 기본값 1.0
    - γ_s를 학습 할인율(0.999)과 같게 하면 이론상 최적 정책 불변이 엄밀히 성립하지만,
      Φ가 음수라서 가만히 있어도 매 tick (1−γ)·|Φ| ≈ +0.003 이 생겨 시간 비용(−1/300)을 거의 상쇄한다.
    - γ_s = 1.0이면 이 효과가 없다. 대신 "목표에 가까운 상태를 아주 조금 더 선호"하는 편향이 생기는데,
      방향이 원래 목표와 같아서 문제되지 않는다.

Φ 정의 (거리는 벽만 고려한 8방향 이동 칸 수)
    Φ = −scale × Σ (구조되지 않은 생존자별 남은 거리)
      - 미합류 생존자 : 로봇 → 생존자 거리 + 생존자 → 가장 가까운 출구 거리
      - 합류한 생존자 : 생존자 → 가장 가까운 출구 거리
        (동행·부축·지원 인계 대기 모두 "합류". 인계 대기 중에도 거리는 그대로 두고,
         인계가 끝나 구조 완료되는 순간 0이 된다 → 출구 탈출과 똑같이 취급)
      - 구조 완료     : 0
      - 사망          : 사망 직전 값으로 고정 (사망으로 Φ가 갑자기 커져 "보상"이 생기는 것을 막음)

거리는 보상 계산에만 쓰고 관측에는 넣지 않는다. 정책에 숨김 정보(벽 구조)가 새지 않는다.

② env.py 적용 예
    from shaping import ShapingPotential

    def reset(...):
        ...
        self.shaper = ShapingPotential(self.world, scale=0.1)   # gamma 기본 1.0
        self.phi = self.shaper.potential(self.robot_pos, self.survivor_positions(), self.survivor_statuses())

    def step(...):
        ... (원래 보상 r 계산까지 끝낸 뒤)
        phi_next = self.shaper.potential(self.robot_pos, self.survivor_positions(), self.survivor_statuses())
        shaping = self.shaper.shaping_reward(self.phi, phi_next)
        self.phi = phi_next
        info["base_reward"] = r
        info["shaping_reward"] = shaping
        if self.use_shaping:          # 학습 때만 True, 검증·평가 때는 False
            r += shaping

    - 종료(terminated) tick에도 Φ(s')를 실제 상태로 계산한다 (0으로 바꾸지 않는다).
      0으로 바꾸면 Φ가 음수라서 "로봇이 죽어서 끝나는 것"에 보너스가 생긴다.
    - 검증·최종 평가의 return·구조율은 base_reward로만 계산한다.
"""
from __future__ import annotations

import numpy as np

from generation import exit_distance_map
from world import World, bfs_distances

UNJOINED = "unjoined"
JOINED = "joined"
RESCUED = "rescued"
DEAD = "dead"

# ②의 상태 이름을 그대로 넘겨도 되도록 흔한 이름을 받아 준다 (대소문자 무시)
_STATUS_ALIASES = {
    UNJOINED: {"unjoined", "not_joined", "waiting", "미합류"},
    JOINED: {"joined", "following", "follow", "accompanied", "escort", "supported", "support",
             "carried", "handoff", "handoff_wait", "handoff_pending", "awaiting_handoff",
             "동행", "부축", "부축 중", "인계 대기"},
    RESCUED: {"rescued", "saved", "evacuated", "handed_over", "구조", "구조 완료"},
    DEAD: {"dead", "died", "사망"},
}


def normalize_status(s) -> str:
    key = getattr(s, "name", s)        # Enum이면 이름 사용
    key = str(key).strip().lower()
    for canon, names in _STATUS_ALIASES.items():
        if key in names:
            return canon
    raise ValueError(f"알 수 없는 생존자 상태: {s!r} (shaping._STATUS_ALIASES에 추가하세요)")


class ShapingPotential:
    def __init__(self, world: World, scale: float = 0.1, gamma: float = 1.0):
        self.world = world
        self.scale = float(scale)
        self.gamma = float(gamma)
        self._exit_dist = exit_distance_map(world.wall, world.exits)
        self._far = int(max(self._exit_dist.max(), 1)) * 2   # 도달 불가 칸에 쓸 큰 거리
        self._from_cache: dict = {}
        self.reset()

    def reset(self) -> None:
        self._last_terms: list | None = None
        self._frozen: dict = {}

    # ---------------------------------------------------------------- 거리
    def _d_exit(self, pos) -> int:
        d = int(self._exit_dist[pos[1], pos[0]])
        return d if d >= 0 else self._far

    def _d_between(self, a, b) -> int:
        b = tuple(b)
        if b not in self._from_cache:
            self._from_cache[b] = bfs_distances(self.world.wall, b)
        d = int(self._from_cache[b][a[1], a[0]])
        return d if d >= 0 else self._far

    # ---------------------------------------------------------------- Φ
    def terms(self, robot_pos, survivor_pos, statuses) -> list:
        """생존자별 남은 거리 (scale 곱하기 전). 디버깅·로그용."""
        statuses = [normalize_status(s) for s in statuses]
        out = []
        for i, (p, st) in enumerate(zip(survivor_pos, statuses)):
            if st == RESCUED:
                out.append(0.0)
            elif st == DEAD:
                if i not in self._frozen:
                    prev = self._last_terms[i] if self._last_terms is not None else 0.0
                    self._frozen[i] = prev
                out.append(self._frozen[i])
            elif st == UNJOINED:
                out.append(float(self._d_between(robot_pos, p) + self._d_exit(p)))
            else:  # JOINED
                out.append(float(self._d_exit(p)))
        self._last_terms = out
        return out

    def potential(self, robot_pos, survivor_pos, statuses) -> float:
        """Φ(s). 매 step 한 번씩, 상태가 바뀐 뒤에 순서대로 호출한다."""
        return -self.scale * float(sum(self.terms(robot_pos, survivor_pos, statuses)))

    def shaping_reward(self, phi_prev: float, phi_next: float) -> float:
        return self.gamma * phi_next - phi_prev


# ---------------------------------------------------------------------------
# 데모: python shaping.py --level 0 --seed 0
# 실제 이동 규칙(②) 없이, 벽 기준 최단 경로로만 움직이는 단순화된 시뮬레이션으로
# 전략별 보조 보상의 크기를 비교한다. (잔해 넘기 시간·이동 실패는 무시)
# ---------------------------------------------------------------------------
def _demo(level: int, seed: int, scale: float, shaping_gamma: float, n_random: int, gamma: float = 0.999) -> None:
    from curriculum import curriculum_config
    from generation import generate_scenario
    from world import neighbors_wall

    TIME_COST, RESCUE, BOTH_BONUS = 1 / 300, 10.0, 10.0

    def path(w, s, g):
        dist = bfs_distances(w.wall, g)
        out, p = [tuple(s)], tuple(s)
        while p != tuple(g):
            p = min(neighbors_wall(w.wall, p), key=lambda n: dist[n[1], n[0]] if dist[n[1], n[0]] >= 0 else 10 ** 9)
            out.append(p)
        return out

    def run(w, script):
        """script: [(robot_pos, [posA, posB], [stA, stB], base_reward), ...] (첫 원소 = 시작 상태)"""
        sh = ShapingPotential(w, scale=scale, gamma=shaping_gamma)
        phi = sh.potential(*script[0][:3])
        G_base = G_shape = 0.0
        for t, (r, sp, st, base) in enumerate(script[1:]):
            nxt = sh.potential(r, sp, st)
            f = sh.shaping_reward(phi, nxt)
            phi = nxt
            G_base += gamma ** t * base
            G_shape += gamma ** t * f
        return G_base, G_shape, len(script) - 1

    w = generate_scenario(curriculum_config(level), seed=seed)
    a, b = map(tuple, w.survivor_pos)
    de = exit_distance_map(w.wall, w.exits)
    ex = min((tuple(e) for e in w.exits), key=lambda e: bfs_distances(w.wall, b)[e[1], e[0]])

    # 전략 1: A를 데리고 B에게 가서 합류 → 둘 다 출구로
    s1 = [(a, [a, b], ["joined", "unjoined"], 0.0)]
    for p in path(w, a, b)[1:]:
        s1.append((p, [p, b], ["joined", "unjoined"], -TIME_COST))
    for p in path(w, b, ex)[1:]:
        done = p == ex
        st = ["rescued", "rescued"] if done else ["joined", "joined"]
        s1.append((p, [p, p], st, -TIME_COST + (2 * RESCUE + BOTH_BONUS if done else 0.0)))

    # 전략 2: 시작하자마자 A 지원 요청 → 40 tick 뒤 인계 → 이후 600 tick까지 제자리 (지금 모델의 행동)
    s2 = [(a, [a, b], ["joined", "unjoined"], 0.0)]
    for t in range(1, 601):
        handed = t >= 41
        st = ["rescued" if handed else "joined", "unjoined"]
        base = -TIME_COST + (RESCUE if t == 41 else 0.0) + (-1.0 if t == 1 else 0.0)
        s2.append((a, [a, b], st, base))

    # 전략 3: A를 데리고 무작위로 600 tick 이동
    rng = np.random.default_rng(seed)
    rand = []
    for _ in range(n_random):
        p, s3 = a, [(a, [a, b], ["joined", "unjoined"], 0.0)]
        for _t in range(600):
            nb = list(neighbors_wall(w.wall, p))
            p = nb[int(rng.integers(0, len(nb)))]
            s3.append((p, [p, b], ["joined", "unjoined"], -TIME_COST))
        rand.append(run(w, s3))

    print(f"[단계 {level}, seed {seed}] A {a} → B {b} (거리 {int(bfs_distances(w.wall, a)[b[1], b[0]])}), "
          f"B → 출구 {ex} (거리 {int(de[b[1], b[0]])}), scale={scale}, 보조 보상 γ={shaping_gamma}")
    print(f"{'전략':<34}{'tick':>6}{'원래 보상':>11}{'보조 보상':>11}{'합계':>9}")
    for name, (gb, gs, n) in [("B에게 가서 둘 다 탈출 (이상적 경로)", run(w, s1)),
                              ("A만 지원 요청하고 대기 (현재 모델)", run(w, s2))]:
        print(f"{name:<34}{n:>6}{gb:>11.2f}{gs:>11.2f}{gb + gs:>9.2f}")
    gb, gs = np.mean([r[0] for r in rand]), np.mean([r[1] for r in rand])
    print(f"{'A 데리고 무작위 이동 (평균 ' + str(n_random) + '회)':<34}{600:>6}{gb:>11.2f}{gs:>11.2f}{gb + gs:>9.2f}")
    print(f"※ 학습 할인율 {gamma}로 할인한 합. 이동 실패·잔해 시간은 무시한 단순 계산")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="전략별 보조 보상 크기 비교")
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=0.1)
    ap.add_argument("--shaping-gamma", type=float, default=1.0)
    ap.add_argument("--n-random", type=int, default=50)
    args = ap.parse_args()
    _demo(args.level, args.seed, args.scale, args.shaping_gamma, args.n_random)