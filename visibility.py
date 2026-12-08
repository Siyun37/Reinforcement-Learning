"""
visibility.py - 로봇 3×3 시야 (담당: ①)

규칙 (문서 4장)
- 로봇 중심 3×3. 반환 배열은 [dy + 1, dx + 1]로 접근 (가운데 [1, 1]이 로봇 칸)
- 가운데와 상하좌우 4칸은 지도 안이면 항상 보임
- 대각선 칸은 world.DIAGONAL_BLOCK_RULE에 따라 벽 모서리에 가려짐
  (기본 "both": 맞닿은 상하좌우 두 칸이 모두 벽이면 가려짐)
- 경고: 보이는 칸에서만, 매 tick 칸별로 위험도 1/2/3 → 20/50/80%

반환값에는 위험도 같은 숨김 정보를 넣지 않는다. ③은 이 결과로 관측을 인코딩한다.
"""
from __future__ import annotations

import numpy as np

from hazards import warning_at
from world import World, diagonal_blocked, in_bounds


def sense_terrain(world: World, robot_pos: tuple, tick: int) -> dict:
    """로봇 주변 3×3 관측.

    반환 (모두 shape (3, 3))
    - out_of_map : 지도 밖
    - occluded   : 벽에 가려 안 보임
    - visible    : 보임 (지도 안 & 가려지지 않음)
    - wall       : 보이는 벽
    - floor      : 보이는 통로 (출구 포함)
    - exit       : 보이는 출구
    - debris     : 보이는 칸의 잔해 단계 0~3 (안 보이면 0)
    - warning    : 보이는 칸의 현재 경고
    """
    rx, ry = robot_pos
    shape = (3, 3)
    out = {
        "out_of_map": np.zeros(shape, dtype=bool),
        "occluded": np.zeros(shape, dtype=bool),
        "visible": np.zeros(shape, dtype=bool),
        "wall": np.zeros(shape, dtype=bool),
        "floor": np.zeros(shape, dtype=bool),
        "exit": np.zeros(shape, dtype=bool),
        "debris": np.zeros(shape, dtype=np.int8),
        "warning": np.zeros(shape, dtype=bool),
    }
    exits = {tuple(e) for e in world.exits}

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            i, j = dy + 1, dx + 1
            x, y = rx + dx, ry + dy
            if not in_bounds(x, y, world.wall.shape):
                out["out_of_map"][i, j] = True
                continue
            if dx != 0 and dy != 0 and diagonal_blocked(world.wall, rx, ry, dx, dy):
                out["occluded"][i, j] = True
                continue
            out["visible"][i, j] = True
            if world.wall[y, x]:
                out["wall"][i, j] = True
                continue
            out["floor"][i, j] = True
            out["exit"][i, j] = (x, y) in exits
            out["debris"][i, j] = world.debris[y, x]
            out["warning"][i, j] = warning_at(world, tick, x, y)
    return out


VIEW_LEGEND = ("기호: # 벽, . 통로, E 출구, 1~3 잔해 단계, ! 경고, "
               "? 가려짐, X 지도 밖, R 로봇, A/B 생존자")


def format_view(view: dict, robot_pos: tuple, survivors: dict | None = None) -> str:
    """sense_terrain 결과를 좌표가 붙은 3×3 격자 문자열로 만든다.

    survivors: {(x, y): "A"} 처럼 표시할 생존자. 보이는 칸에 있을 때만 표시된다.
    """
    rx, ry = robot_pos
    survivors = survivors or {}
    width = 7
    lines = ["        " + "".join(f"x={rx + dx:<{width - 2}}" for dx in (-1, 0, 1))]
    for dy in (-1, 0, 1):
        cells = []
        for dx in (-1, 0, 1):
            i, j = dy + 1, dx + 1
            x, y = rx + dx, ry + dy
            if view["out_of_map"][i, j]:
                tok = "X"
            elif view["occluded"][i, j]:
                tok = "?"
            elif view["wall"][i, j]:
                tok = "#"
            else:
                parts = []
                if (dx, dy) == (0, 0):
                    parts.append("R")
                if (x, y) in survivors:
                    parts.append(survivors[(x, y)])
                if view["exit"][i, j]:
                    parts.append("E")
                if view["debris"][i, j] > 0:
                    parts.append(str(int(view["debris"][i, j])))
                tok = ",".join(parts) if parts else "."
                if view["warning"][i, j]:
                    tok += "!"
            cells.append(f"{tok:<{width}}")
        lines.append(f"  y={ry + dy:<4}" + "".join(cells))
    return "\n".join(lines)


def describe_start(world: World, tick: int = 0, verbose: bool = False) -> str:
    """에피소드 시작 시 로봇이 받는 위치 정보와 주변 3×3을 문자열로 만든다.

    - 로봇 위치 = 생존자 A 위치 (A와 함께 시작)
    - 생존자 B 위치 (문서: 로봇에게 알려줌)
    - 출구 위치 (문서: 좌표만 알려줌)
    - 주변 3×3 격자
    verbose=True이면 sense_terrain의 채널별 0/1 값도 함께 출력 (③의 인코딩 확인용)
    """
    robot = tuple(world.start)
    a, b = tuple(world.survivor_pos[0]), tuple(world.survivor_pos[1])
    view = sense_terrain(world, robot, tick)
    shown = {robot: "A"} if a == robot else {}
    if b in visible_cells(world, robot):
        shown[b] = "B"

    lines = [
        f"[시작 관측] seed={world.seed}, tick={tick}",
        f"로봇 위치 (= A 위치): {robot}",
        f"생존자 A 위치       : {a}",
        f"생존자 B 위치       : {b}",
        f"출구 위치           : {', '.join(str(tuple(e)) for e in world.exits)}",
        "",
        "주변 3×3 (가운데 = 로봇)",
        format_view(view, robot, shown),
        VIEW_LEGEND,
    ]
    if verbose:
        lines.append("")
        lines.append("채널별 값 (행 = 위→아래, 열 = 왼쪽→오른쪽)")
        for key in ("floor", "wall", "exit", "occluded", "out_of_map", "warning"):
            rows = [" ".join(str(int(v)) for v in row) for row in view[key]]
            lines.append(f"  {key:<10} " + " | ".join(rows))
        rows = [" ".join(str(int(v)) for v in row) for row in view["debris"]]
        lines.append(f"  {'debris':<10} " + " | ".join(rows))
    return "\n".join(lines)


def visible_cells(world: World, robot_pos: tuple) -> list:
    """현재 보이는 지도 안 칸 [(x, y), ...]. ②가 B 발견 판정에 사용."""
    rx, ry = robot_pos
    cells = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x, y = rx + dx, ry + dy
            if not in_bounds(x, y, world.wall.shape):
                continue
            if dx != 0 and dy != 0 and diagonal_blocked(world.wall, rx, ry, dx, dy):
                continue
            cells.append((x, y))
    return cells


if __name__ == "__main__":
    import argparse

    from generation import generate_scenario

    ap = argparse.ArgumentParser(description="에피소드 시작 시 로봇이 받는 정보 출력")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true", help="채널별 0/1 값도 출력")
    ap.add_argument("--level", type=int, default=3, help="curriculum 단계 0~3 (3 = 문서 설정)")
    args = ap.parse_args()
    from curriculum import curriculum_config
    print(describe_start(generate_scenario(curriculum_config(args.level), seed=args.seed), verbose=args.verbose))