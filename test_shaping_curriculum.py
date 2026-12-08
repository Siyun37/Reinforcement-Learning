"""보조 보상(shaping.py)과 curriculum(curriculum.py) 테스트.  실행: python -m pytest -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from curriculum import MAX_LEVEL, CurriculumSchedule, AdaptiveCurriculum, curriculum_config  # noqa: E402
from generation import GenConfig, exit_distance_map, generate_scenario, make_fixed_world  # noqa: E402
from shaping import ShapingPotential, normalize_status  # noqa: E402
from world import bfs_distances, neighbors_wall  # noqa: E402


# ---------------------------------------------------------------- curriculum
@pytest.mark.parametrize("level", range(MAX_LEVEL + 1))
def test_levels_generate_and_respect_limits(level):
    cfg = curriculum_config(level)
    for s in range(30):
        w = generate_scenario(cfg, seed=1000 * level + s)
        a, b = w.survivor_pos
        d_ab = bfs_distances(w.wall, a)[b[1], b[0]]
        if cfg.max_ab_distance is not None:
            assert cfg.min_ab_distance <= d_ab <= cfg.max_ab_distance
        if cfg.max_exit_distance is not None:
            de = exit_distance_map(w.wall, w.exits)
            assert de[a[1], a[0]] <= cfg.max_exit_distance
            assert de[b[1], b[0]] <= cfg.max_exit_distance
        n_risk = cfg.n_risk2_zones * cfg.risk2_cells_per_zone + cfg.n_risk1_near + cfg.n_risk1_scattered
        assert int((w.risk > 0).sum()) == n_risk
        lo, hi = cfg.n_debris_range
        assert lo <= int((w.debris > 0).sum()) <= hi


def test_level3_is_document_default():
    assert curriculum_config(3) == GenConfig()
    a, b = generate_scenario(curriculum_config(3), seed=5), generate_scenario(seed=5)
    assert np.array_equal(a.wall, b.wall) and np.array_equal(a.debris, b.debris)


def test_schedule():
    sch = CurriculumSchedule(boundaries=(10, 20, 30), replay_prob=0.0)
    assert [sch.level_at(t) for t in (0, 9, 10, 25, 99)] == [0, 0, 1, 2, 3]
    rng = np.random.default_rng(0)
    sch2 = CurriculumSchedule(boundaries=(10, 20, 30), replay_prob=1.0)
    assert all(sch2.sample_level(25, rng) < 2 for _ in range(50))


def test_adaptive_promotes():
    cur = AdaptiveCurriculum(threshold=0.5, window=10)
    for _ in range(10):
        cur.record(True)
    assert cur.level == 1


# ---------------------------------------------------------------- shaping
def _greedy_path(w, start, goal):
    """벽 기준 최단 경로 (테스트용)."""
    dist = bfs_distances(w.wall, goal)
    path, p = [tuple(start)], tuple(start)
    while p != tuple(goal):
        p = min(neighbors_wall(w.wall, p), key=lambda n: dist[n[1], n[0]] if dist[n[1], n[0]] >= 0 else 1e9)
        path.append(p)
    return path


def test_potential_rises_when_approaching_b_and_join_is_seamless():
    w = make_fixed_world("basic")
    sh = ShapingPotential(w, scale=0.1, gamma=1.0)
    a, b = w.survivor_pos
    phis = []
    for p in _greedy_path(w, a, b):
        # A는 동행, B는 미합류. 로봇과 A가 같이 이동
        phis.append(sh.potential(p, [p, b], ["joined", "unjoined"]))
    # B에게 다가가는 동안 B 쪽 항은 감소해야 함 (A 쪽은 출구와 멀어질 수 있음)
    sh2 = ShapingPotential(w, scale=1.0, gamma=1.0)
    b_terms = [sh2.terms(p, [p, b], ["joined", "unjoined"])[1] for p in _greedy_path(w, a, b)]
    assert all(x > y for x, y in zip(b_terms, b_terms[1:]))
    # 합류 순간 값이 튀지 않음: 로봇이 B 칸에 오면 '미합류'와 '합류'의 B 항이 같다
    t_unj = sh2.terms(b, [b, b], ["joined", "unjoined"])[1]
    t_j = sh2.terms(b, [b, b], ["joined", "joined"])[1]
    assert t_unj == t_j


def test_rescued_is_zero_and_all_rescued_potential_zero():
    w = make_fixed_world("basic")
    sh = ShapingPotential(w)
    assert sh.potential((1, 1), [None, None], ["rescued", "rescued"]) == 0.0


def test_death_does_not_give_bonus():
    w = make_fixed_world("basic")
    sh = ShapingPotential(w, scale=0.1, gamma=1.0)
    a, b = w.survivor_pos
    phi0 = sh.potential(a, [a, b], ["joined", "unjoined"])
    phi1 = sh.potential(a, [a, b], ["joined", "dead"])
    assert sh.shaping_reward(phi0, phi1) == pytest.approx(0.0), "B 사망 순간 보조 보상 0"
    # 이후 로봇이 움직여도 죽은 B 항은 고정
    phi2 = sh.potential((3, 3), [(3, 3), b], ["joined", "dead"])
    t = sh.terms((3, 3), [(3, 3), b], ["joined", "dead"])
    assert t[1] == pytest.approx(sh.terms(a, [a, b], ["joined", "dead"])[1])
    assert phi2 != phi1  # A 쪽 항은 계속 변함


def test_full_rescue_telescopes():
    """γ=1이면 보조 보상 합 = Φ(끝) − Φ(시작). 둘 다 구조하면 −Φ(시작) > 0."""
    w = make_fixed_world("basic")
    sh = ShapingPotential(w, scale=0.1, gamma=1.0)
    a, b = w.survivor_pos
    ex = w.exits[0]
    total, phi = 0.0, sh.potential(a, [a, b], ["joined", "unjoined"])
    phi_start = phi
    for p in _greedy_path(w, a, b)[1:]:
        nxt = sh.potential(p, [p, b], ["joined", "unjoined"])
        total += sh.shaping_reward(phi, nxt); phi = nxt
    for p in _greedy_path(w, b, ex)[1:]:
        st = ["joined", "joined"] if p != tuple(ex) else ["rescued", "rescued"]
        nxt = sh.potential(p, [p, p], st)
        total += sh.shaping_reward(phi, nxt); phi = nxt
    assert phi == 0.0
    assert total == pytest.approx(-phi_start)


def test_status_aliases():
    assert normalize_status("FOLLOWING") == "joined"
    assert normalize_status("부축 중") == "joined"
    assert normalize_status("handoff_wait") == "joined"
    assert normalize_status("미합류") == "unjoined"
    with pytest.raises(ValueError):
        normalize_status("teleported")