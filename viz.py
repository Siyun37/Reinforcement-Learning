"""
viz.py - 지도 시각화 (담당: ①)

1) 창으로 보기 (gymnasium의 render_mode="human"처럼)
       python viz.py --seed 0
   키: Space 일시정지 / → 또는 N 다음 seed / R 위험도 표시 켜기·끄기 / Q·Esc 종료
   pygame이 있으면 pygame 창, 없으면 matplotlib 창을 쓴다.  (pip install pygame 추천)

2) RGB 배열로 받기 (gymnasium의 render_mode="rgb_array"처럼)
       from viz import render_rgb
       frame = render_rgb(world, robot_pos=(3, 4))   # uint8 [H*cell, W*cell, 3]

3) 글자로 보기
       from viz import render_ascii
       print(render_ascii(world))

학습 코드에서는 import하지 않아도 된다. pygame·matplotlib은 창을 띄울 때만 불러온다.

그림 범례
- 검정: 벽 / 밝은 회색: 통로 / 초록: 출구
- 갈색(연함→진함): 잔해 1·2·3단계
- 빨간 테두리(연함→진함): 위험도 1·2·3 (숨김 정보, 디버깅 전용)
- 빨간 점(칸 오른쪽 위): 이번 tick 경고 (로봇 시야 안에서만)
- 파란 원: 생존자 A / 청록 원: 생존자 B / 주황 고리: 로봇
- 노란 테두리: 로봇의 3×3 시야, 회색 빗금: 벽에 가려진 칸
"""
from __future__ import annotations

import numpy as np

from world import World, diagonal_blocked, in_bounds

COLORS = {
    "floor": (236, 236, 230),
    "grid": (205, 205, 198),
    "wall": (40, 40, 46),
    "exit": (60, 170, 90),
    "debris": {1: (214, 190, 150), 2: (172, 132, 84), 3: (110, 72, 36)},
    "risk": {1: (255, 190, 190), 2: (245, 120, 120), 3: (210, 30, 30)},
    "warning": (230, 20, 20),
    "A": (45, 95, 220),
    "B": (0, 170, 200),
    "robot": (245, 140, 20),
    "view": (250, 205, 30),
    "occluded": (150, 150, 150),
}


# ---------------------------------------------------------------------------
# 그리기 도우미 (numpy만 사용)
# ---------------------------------------------------------------------------
def _fill(img, x, y, cell, color, pad=0):
    img[y * cell + pad:(y + 1) * cell - pad, x * cell + pad:(x + 1) * cell - pad] = color


def _frame(img, x, y, cell, color, thick):
    y0, y1, x0, x1 = y * cell, (y + 1) * cell, x * cell, (x + 1) * cell
    img[y0:y0 + thick, x0:x1] = color
    img[y1 - thick:y1, x0:x1] = color
    img[y0:y1, x0:x0 + thick] = color
    img[y0:y1, x1 - thick:x1] = color


def _disk(img, x, y, cell, color, r_ratio, ring=0.0):
    yy, xx = np.mgrid[0:cell, 0:cell]
    c = (cell - 1) / 2
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    r = cell * r_ratio
    mask = d <= r if ring <= 0 else (d <= r) & (d >= r - cell * ring)
    patch = img[y * cell:(y + 1) * cell, x * cell:(x + 1) * cell]
    patch[mask] = color


def _hatch(img, x, y, cell, color):
    yy, xx = np.mgrid[0:cell, 0:cell]
    patch = img[y * cell:(y + 1) * cell, x * cell:(x + 1) * cell]
    patch[((xx + yy) % 6) < 2] = color


def _view_cells(world: World, robot_pos: tuple):
    rx, ry = robot_pos
    visible, occluded = [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x, y = rx + dx, ry + dy
            if not in_bounds(x, y, world.wall.shape):
                continue
            if dx and dy and diagonal_blocked(world.wall, rx, ry, dx, dy):
                occluded.append((x, y))
            else:
                visible.append((x, y))
    return visible, occluded


# ---------------------------------------------------------------------------
# 공개 함수
# ---------------------------------------------------------------------------
def render_rgb(world: World, robot_pos: tuple | None = None, tick: int | None = None,
               cell: int = 32, show_risk: bool = True, show_view: bool = True,
               survivors: list | None = None) -> np.ndarray:
    """지도를 RGB 이미지(uint8, [H*cell, W*cell, 3])로 그린다.

    robot_pos : 로봇 위치. 주면 로봇과 3×3 시야를 그림
    tick      : 주면 시야 안 경고를 그림 (hazards와 같은 난수표 사용)
    survivors : 그릴 생존자 위치 [A, B]. None이면 world.survivor_pos.
                구조·사망·인계로 사라진 생존자는 해당 자리에 None을 넣으면 된다 (②가 전달).
    """
    h, w = world.wall.shape
    img = np.empty((h * cell, w * cell, 3), dtype=np.uint8)
    img[:] = COLORS["grid"]
    exits = {tuple(e) for e in world.exits}

    for y in range(h):
        for x in range(w):
            if world.wall[y, x]:
                _fill(img, x, y, cell, COLORS["wall"])
                continue
            stage = int(world.debris[y, x])
            color = COLORS["debris"][stage] if stage > 0 else COLORS["floor"]
            _fill(img, x, y, cell, color, pad=1)
            if (x, y) in exits:
                _fill(img, x, y, cell, COLORS["exit"], pad=cell // 5)
                if stage > 0:
                    _fill(img, x, y, cell, COLORS["debris"][stage], pad=cell // 3)
            if show_risk and world.risk[y, x] > 0:
                _frame(img, x, y, cell, COLORS["risk"][int(world.risk[y, x])], max(2, cell // 10))

    if robot_pos is not None and show_view:
        visible, occluded = _view_cells(world, robot_pos)
        for x, y in occluded:
            _hatch(img, x, y, cell, COLORS["occluded"])
        for x, y in visible:
            _frame(img, x, y, cell, COLORS["view"], max(1, cell // 16))
        if tick is not None and world.rng is not None:
            from hazards import warning_at
            for x, y in visible:
                if not world.wall[y, x] and warning_at(world, tick, x, y):
                    s = max(3, cell // 5)
                    img[y * cell + 3:y * cell + 3 + s, (x + 1) * cell - 3 - s:(x + 1) * cell - 3] = COLORS["warning"]

    pos = world.survivor_pos if survivors is None else survivors
    for i, p in enumerate(pos):
        if p is not None:
            _disk(img, p[0], p[1], cell, COLORS["AB"[i]], 0.28)

    if robot_pos is not None:
        _disk(img, robot_pos[0], robot_pos[1], cell, COLORS["robot"], 0.42, ring=0.1)
    return img


def render_ascii(world: World, robot_pos: tuple | None = None, layer: str = "debris") -> str:
    """layer="debris": 잔해 단계 / layer="risk": 위험도 (숨김 정보, 디버깅 전용)

    기호: '#' 벽, 'E' 출구, 'A'/'B' 생존자, 'R' 로봇, '.' 빈 통로, '1'~'3' 잔해 또는 위험도
    """
    h, w = world.wall.shape
    exits = {tuple(e) for e in world.exits}
    surv = {tuple(p): "AB"[i] for i, p in enumerate(world.survivor_pos) if p is not None}
    rows = []
    for y in range(h):
        row = []
        for x in range(w):
            if robot_pos is not None and (x, y) == tuple(robot_pos):
                ch = "R"
            elif (x, y) in surv:
                ch = surv[(x, y)]
            elif world.wall[y, x]:
                ch = "#"
            elif (x, y) in exits:
                ch = "E"
            else:
                v = int(world.debris[y, x] if layer == "debris" else world.risk[y, x])
                ch = str(v) if v > 0 else "."
            row.append(ch)
        rows.append("".join(row))
    return "\n".join(rows)


def save_png(frame: np.ndarray, path: str) -> None:
    """RGB 배열을 PNG로 저장 (Pillow 필요)."""
    from PIL import Image
    Image.fromarray(frame).save(path)


class Viewer:
    """render_rgb 결과를 창에 띄운다. gymnasium의 render_mode="human"에 해당.

        viewer = Viewer(fps=10)
        alive = viewer.show(frame, caption="tick 12")   # 창을 닫으면 False
        keys = viewer.keys                                # 이번 프레임에 눌린 키 이름 목록
        viewer.close()
    """

    def __init__(self, title: str = "RL-Final", fps: int = 10, backend: str | None = None):
        self.title = title
        self.fps = fps
        self.keys: list = []
        self.backend = backend or self._pick_backend()
        self._screen = None
        self._clock = None
        self._fig = self._im = None
        self._mpl_keys: list = []

    @staticmethod
    def _pick_backend() -> str:
        try:
            import pygame  # noqa: F401
            return "pygame"
        except ImportError:
            return "matplotlib"

    def show(self, frame: np.ndarray, caption: str = "") -> bool:
        if self.backend == "pygame":
            return self._show_pygame(frame, caption)
        return self._show_mpl(frame, caption)

    # --- pygame -----------------------------------------------------------
    def _show_pygame(self, frame, caption):
        import pygame

        if self._screen is None:
            pygame.init()
            self._screen = pygame.display.set_mode((frame.shape[1], frame.shape[0]))
            self._clock = pygame.time.Clock()
        self.keys = []
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.close()
                return False
            if ev.type == pygame.KEYDOWN:
                self.keys.append(pygame.key.name(ev.key))
        pygame.display.set_caption(f"{self.title}  {caption}")
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(frame.swapaxes(0, 1)))
        self._screen.blit(surf, (0, 0))
        pygame.display.flip()
        self._clock.tick(self.fps)
        return True

    # --- matplotlib -------------------------------------------------------
    def _show_mpl(self, frame, caption):
        import matplotlib.pyplot as plt

        if self._fig is None:
            plt.ion()
            self._fig, ax = plt.subplots(figsize=(6, 6))
            ax.axis("off")
            self._im = ax.imshow(frame, interpolation="nearest")
            self._fig.canvas.mpl_connect("key_press_event", lambda e: self._mpl_keys.append(e.key))
            self._fig.canvas.mpl_connect("close_event", lambda e: setattr(self, "_fig", "closed"))
            plt.show(block=False)
        if self._fig == "closed":
            return False
        self._im.set_data(frame)
        self._fig.axes[0].set_title(caption, fontsize=10)
        self.keys, self._mpl_keys = self._mpl_keys, []
        plt.pause(1.0 / max(1, self.fps))
        return self._fig != "closed"

    def close(self):
        if self.backend == "pygame" and self._screen is not None:
            import pygame
            pygame.quit()
            self._screen = None
        elif self._fig not in (None, "closed"):
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None


# ---------------------------------------------------------------------------
# 데모: 지도 생성 + 600 tick 붕괴 진행을 창으로 보기
# ---------------------------------------------------------------------------
def _demo(seed: int, fps: int, cell: int, backend: str | None, level: int = 3) -> None:
    from curriculum import curriculum_config
    from generation import generate_scenario
    from hazards import advance_hazards

    viewer = Viewer(fps=fps, backend=backend)
    show_risk, paused = True, False
    while True:
        world = generate_scenario(curriculum_config(level), seed=seed)
        robot = tuple(world.start)
        protected = [tuple(world.survivor_pos[1])]
        t, collapses = 0, 0
        from visibility import describe_start
        print(describe_start(world))
        print(f"(디버깅용 숨김 정보) 유형 {world.survivor_type}, 지원 지연 D={world.support_delay}\n")
        next_seed = False
        while True:
            if not paused and t < world.rng.max_tick:
                t += 1
                collapses += len(advance_hazards(world, t, protected))
            frame = render_rgb(world, robot_pos=robot, tick=max(t, 1), cell=cell, show_risk=show_risk)
            cap = f"단계 {level} | seed {seed} | tick {t}/{world.rng.max_tick} | 붕괴 {collapses}" + (" | 일시정지" if paused else "")
            if not viewer.show(frame, cap):
                return
            for k in viewer.keys:
                k = (k or "").lower()
                if k in ("q", "escape"):
                    viewer.close()
                    return
                if k in ("space", " "):
                    paused = not paused
                if k == "r":
                    show_risk = not show_risk
                if k in ("n", "right"):
                    next_seed = True
            if next_seed:
                seed += 1
                break


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="지도와 붕괴 진행을 창으로 보기")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--cell", type=int, default=36, help="칸 하나의 픽셀 크기")
    ap.add_argument("--backend", choices=["pygame", "matplotlib"], default=None)
    ap.add_argument("--level", type=int, default=3, help="curriculum 단계 0~3 (3 = 문서 설정)")
    ap.add_argument("--ascii", action="store_true", help="창 없이 글자로만 출력")
    ap.add_argument("--png", type=str, default=None, help="창 대신 PNG로 저장")
    args = ap.parse_args()

    if args.ascii or args.png:
        from curriculum import curriculum_config
        from generation import generate_scenario
        wd = generate_scenario(curriculum_config(args.level), seed=args.seed)
        if args.ascii:
            print(render_ascii(wd))
            print()
            print(render_ascii(wd, layer="risk"))
        if args.png:
            save_png(render_rgb(wd, robot_pos=wd.start, tick=1, cell=args.cell), args.png)
            print(f"저장: {args.png}")
    else:
        _demo(args.seed, args.fps, args.cell, args.backend, args.level)