"""
①(지도·붕괴·시야) 모듈 테스트.  실행: 저장소 루트에서  python -m pytest -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generation import GenConfig, generate_scenario, make_fixed_world  # noqa: E402
from hazards import COLLAPSE_DELAY, advance_hazards  # noqa: E402
from visibility import sense_terrain, visible_cells  # noqa: E402
from world import (  # noqa: E402
    DIRS, H, W, bfs_distances, can_move, chebyshev, connected_components, manhattan, next_survivor_cell,
)

SEEDS = list(range(40))


@pytest.fixture(scope="module")
def worlds():
    return [generate_scenario(seed=s) for s in SEEDS]


# ---------------------------------------------------------------- 생성
def test_same_seed_same_world():
    a, b = generate_scenario(seed=7), generate_scenario(seed=7)
    assert np.array_equal(a.wall, b.wall)
    assert np.array_equal(a.debris, b.debris)
    assert np.array_equal(a.risk, b.risk)
    assert a.exits == b.exits and a.survivor_pos == b.survivor_pos
    assert a.survivor_type == b.survivor_type and a.support_delay == b.support_delay


def test_all_floor_connected(worlds):
    for w in worlds:
        labels = connected_components(w.wall)
        assert labels.max() == 0, "통로가 여러 덩어리로 나뉨"
        dist = bfs_distances(w.wall, w.start)
        for p in [w.survivor_pos[1], *w.exits]:
            assert dist[p[1], p[0]] >= 0


def test_exits(worlds):
    h, wd = H, W
    for w in worlds:
        assert len(w.exits) == 2
        for x, y in w.exits:
            assert x in (0, wd - 1) or y in (0, h - 1), "출구는 바깥 테두리에"
            assert not w.wall[y, x]
        assert chebyshev(*w.exits) >= GenConfig().min_exit_chebyshev


def test_debris_counts_and_protection(worlds):
    cfg = GenConfig()
    for w in worlds:
        n = int((w.debris > 0).sum())
        assert cfg.n_debris_range[0] <= n <= cfg.n_debris_range[1]
        assert not (w.debris[w.wall] > 0).any()
        for p in [w.start, w.survivor_pos[1], *w.exits]:
            assert w.debris[p[1], p[0]] == 0
        dist = bfs_distances(w.wall, w.start)
        near = (dist >= 0) & (dist <= 4)
        assert not (w.debris[near] == 3).any(), "시작점 0~4칸에는 3단계 없음"


def test_risk_layout(worlds):
    cfg = GenConfig()
    for w in worlds:
        assert int((w.risk == 2).sum()) == cfg.n_risk2_zones * cfg.risk2_cells_per_zone
        assert int((w.risk == 1).sum()) == cfg.n_risk1_near + cfg.n_risk1_scattered
        assert int((w.risk == 3).sum()) == 0
        assert not ((w.risk > 0) & (w.debris > 0)).any(), "잔해 칸은 위험 칸 후보에서 제외"
        for y, x in zip(*np.nonzero(w.risk > 0)):
            assert manhattan((x, y), w.start) > cfg.safe_radius_manhattan
        for y, x in zip(*np.nonzero(w.risk == 2)):
            assert chebyshev((x, y), w.start) >= cfg.risk2_min_dist_from_start


def test_scenario_variables(worlds):
    for w in worlds:
        assert all(t in ("light", "severe") for t in w.survivor_type)
        assert 30 <= w.support_delay <= 50


# ---------------------------------------------------------------- 붕괴
def test_hazards_independent_of_robot():
    """같은 시나리오면 로봇이 어디 있든 붕괴 결과가 같다 (advance_hazards는 로봇 위치를 받지 않음)."""
    w1, w2 = generate_scenario(seed=3), generate_scenario(seed=3)
    for t in range(1, 601):
        assert advance_hazards(w1, t) == advance_hazards(w2, t)
    assert np.array_equal(w1.debris, w2.debris)


def test_collapse_timing_and_max_rule():
    w = make_fixed_world("empty")
    w.debris[5, 5] = 2
    w.risk[5, 5] = 3
    w.rng.collapse_u[:] = 0.0            # 항상 1단계를 뽑도록
    for t in range(1, COLLAPSE_DELAY):
        assert advance_hazards(w, t) == []
    assert advance_hazards(w, COLLAPSE_DELAY) == [(5, 5)]
    assert w.debris[5, 5] == 2, "max(기존 2, 뽑은 1) = 2"
    assert w.risk[5, 5] == 1 and w.risk3_timer[5, 5] == 0


def test_risk_up_every_10_ticks():
    w = make_fixed_world("empty")
    w.risk[3, 3] = 1
    w.rng.risk_u[:] = 0.0                # 판정마다 항상 상승
    for t in range(1, 10):
        advance_hazards(w, t)
    assert w.risk[3, 3] == 1
    advance_hazards(w, 10)
    assert w.risk[3, 3] == 2, "한 번 판정에 한 단계만 상승"
    for t in range(11, 21):
        advance_hazards(w, t)
    assert w.risk[3, 3] == 3
    collapsed_at = None
    for t in range(21, 60):
        if advance_hazards(w, t):
            collapsed_at = t
            break
    assert collapsed_at == 20 + COLLAPSE_DELAY


def test_protected_cell_never_collapses():
    w = make_fixed_world("empty")
    b = tuple(w.survivor_pos[1])
    w.risk[b[1], b[0]] = 3
    for t in range(1, 200):
        assert b not in advance_hazards(w, t, protected_cells=[b])
    assert w.risk[b[1], b[0]] == 3 and w.risk3_timer[b[1], b[0]] == 0


def test_safe_cells_stay_safe():
    w = generate_scenario(seed=11)
    for t in range(1, 601):
        advance_hazards(w, t)
    assert not (w.risk[w.wall] > 0).any()
    for y in range(H):
        for x in range(W):
            if manhattan((x, y), w.start) <= 2:
                assert w.risk[y, x] == 0


# ---------------------------------------------------------------- 시야
def test_corner_occlusion_and_movement_agree():
    w = make_fixed_world("empty")
    w.wall[4, 5] = True   # 로봇 (5,5)의 위
    w.wall[5, 6] = True   # 로봇 (5,5)의 오른쪽
    view = sense_terrain(w, (5, 5), tick=1)
    assert view["occluded"][0, 2], "오른쪽 위 대각선은 가려짐"
    assert not can_move(w, (5, 5), (1, -1)), "가려진 대각선으로는 이동 불가"
    assert view["visible"][1, 1] and view["visible"][0, 1] and view["visible"][1, 2]
    assert view["wall"][0, 1] and view["wall"][1, 2]
    assert (6, 4) not in visible_cells(w, (5, 5))


def test_out_of_map_and_exit():
    w = make_fixed_world("empty")
    view = sense_terrain(w, (W - 1, 7), tick=1)  # 오른쪽 출구 위에 선 경우
    assert view["out_of_map"][:, 2].all()
    assert view["exit"][1, 1]


def test_warning_only_where_risky():
    w = make_fixed_world("empty")
    w.risk[1, 2] = 3
    w.rng.warn_u[:] = 0.0                # 위험 칸이면 항상 경고
    view = sense_terrain(w, (1, 1), tick=1)
    assert view["warning"][1, 2]
    assert view["warning"].sum() == 1, "위험도 0 칸에는 경고 없음"


def test_view_has_no_hidden_info():
    w = generate_scenario(seed=0)
    view = sense_terrain(w, w.start, tick=1)
    assert "risk" not in view and "survivor_type" not in view


# ---------------------------------------------------------------- 생존자 추종
def test_survivor_path_avoids_stage3():
    w = make_fixed_world("empty")
    w.survivor_pos[1] = (3, 5)
    for y in range(1, H - 1):
        w.debris[y, 4] = 3
    w.debris[H - 2, 4] = 0               # 아래쪽에만 통로
    nxt = next_survivor_cell(w, (3, 5), (6, 5))
    assert nxt is not None and w.debris[nxt[1], nxt[0]] < 3
    assert nxt[1] >= 5, "막힌 벽을 피해 아래로 돌아감"


def test_survivor_path_unreachable_and_same_cell():
    w = make_fixed_world("empty")
    for d in DIRS:
        w.debris[5 + d[1], 5 + d[0]] = 3
    assert next_survivor_cell(w, (5, 5), (10, 10)) is None
    assert next_survivor_cell(w, (2, 2), (2, 2)) == (2, 2)


def test_survivor_path_prefers_cheaper_debris():
    w = make_fixed_world("empty")
    w.debris[5, 6] = 2                   # 직진하면 2단계(5 tick)
    nxt = next_survivor_cell(w, (5, 5), (7, 5))
    assert nxt != (6, 5), "2단계 잔해보다 대각선 우회가 더 싸다"



def test_exit_3x3_never_has_debris():
    from curriculum import curriculum_config
    for level in (0, 3):
        for s in range(20):
            w = generate_scenario(curriculum_config(level), seed=s)
            zone = [(e[0] + dx, e[1] + dy) for e in w.exits for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                    if 0 <= e[0] + dx < W and 0 <= e[1] + dy < H]
            assert all(w.debris[y, x] == 0 and w.risk[y, x] == 0 for x, y in zone), "출구 3×3은 잔해·위험도 0"
            for t in range(1, 601):
                advance_hazards(w, t, [tuple(w.survivor_pos[1])])
            assert all(w.debris[y, x] == 0 for x, y in zone), "600 tick 뒤에도 출구 3×3에 잔해 없음"