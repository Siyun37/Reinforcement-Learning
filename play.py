"""
play.py - 환경을 직접 조작하거나 간단한 규칙 정책으로 돌려보는 디버깅 도구 (담당: ②)

    python play.py                     # 고정 지도 basic, 직접 조작
    python play.py --map empty         # 빈 방
    python play.py --seed 3            # 랜덤 생성 지도 (seed 3)
    python play.py --auto --seed 3     # 간단한 규칙 정책으로 자동 실행
    python play.py --auto --hidden     # 숨김 정보(생존자 유형, D, 위험도)도 표시
    python play.py --gui               # 창에서 키보드로 조작
    python play.py --gui --auto        # 규칙 정책 자동 실행을 애니메이션으로
    python play.py --gif out.gif --seed 0   # 규칙 정책 에피소드 하나를 GIF로 저장

직접 조작 입력: 행동 번호(0~19) 또는 이름 (예: 7, MOVE_S, goto_b, cross). 같은 행동 여러 번은 "11*5".
q 종료, h 도움말
"""
from __future__ import annotations

import argparse

from contracts import Action, SurvivorStatus, TaskKind
from env import USING_FALLBACK_OBS, USING_FALLBACK_PLANNER, RescueEnv

HELP = """행동 번호
  0 GOTO_B   1 GOTO_EXIT1   2 GOTO_EXIT2
  3 MOVE_N   4 MOVE_NE  5 MOVE_E  6 MOVE_SE  7 MOVE_S  8 MOVE_SW  9 MOVE_W  10 MOVE_NW
  11 CROSS   12 REMOVE   13 DETOUR
  14 SUPPORT_A   15 SUPPORT_B   16 RELEASE   17 REQUEST_A   18 REQUEST_B   19 WAIT
지도 기호: R 로봇, A/B 생존자, # 벽, E 출구, 1~3 잔해 단계 ((y는 아래로 증가))
"""


def parse_action(text: str):
    text = text.strip()
    n = 1
    if "*" in text:
        text, k = text.split("*", 1)
        n = int(k)
    text = text.strip()
    if text.isdigit():
        return Action(int(text)), n
    return Action[text.upper()], n


def describe(env: RescueEnv, show_hidden: bool) -> str:
    v = env.view
    lines = [env.render()]
    for name, s in zip("AB", v.survivors):
        lines.append(f"  {name}: {s.status.name:<16} pos={s.pos}  직전 이동={s.last_outcome.name}")
    t = v.task
    if t.kind != TaskKind.NONE:
        lines.append(f"  작업: {t.kind.name} {t.done}/{t.need} 대상={t.target}")
    sp = v.support
    if sp.requested:
        lines.append(f"  지원: 대상={'AB'[sp.target]} 요청 후 {sp.elapsed} tick")
    lines.append(f"  target_cell={v.target_cell}  우회 목록={sorted(v.excluded_cells)}  출구={v.exits}")
    if show_hidden:
        h = env._hidden_info()
        lines.append(f"  [숨김] 유형={h['survivor_type']} D={h['support_delay']} B발견={h['b_discovered']}")
    return "\n".join(lines)


def rule_policy(env: RescueEnv) -> Action:
    """아주 단순한 규칙: B 합류 → 가까운 출구. 앞이 잔해면 넘기(2단계 이하) 또는 제거."""
    v = env.view
    a, b = v.survivors
    if v.task.kind == TaskKind.CROSS:
        return Action.CROSS
    tc = v.target_cell
    if tc is not None and tc != v.robot_pos:
        dx, dy = tc[0] - v.robot_pos[0], tc[1] - v.robot_pos[1]
        stage = int(v.terrain["debris"][dy + 1, dx + 1]) if max(abs(dx), abs(dy)) == 1 else 0
        if stage in (1, 2) and env.supported is None:
            return Action.CROSS
        if stage == 3:
            return Action.REMOVE if abs(dx) + abs(dy) == 1 else Action.DETOUR
    if b.status == SurvivorStatus.NOT_JOINED:
        return Action.GOTO_B
    rx, ry = v.robot_pos
    d = [max(abs(e[0] - rx), abs(e[1] - ry)) for e in v.exits]
    return Action.GOTO_EXIT1 if d[0] <= d[1] else Action.GOTO_EXIT2


# ---------------------------------------------------------------------------
# 창 모드 (①의 viz.Viewer 사용: pygame이 있으면 pygame, 없으면 matplotlib)
# ---------------------------------------------------------------------------
GUI_KEYS = {
    "q": Action.MOVE_NW, "w": Action.MOVE_N, "e": Action.MOVE_NE,
    "a": Action.MOVE_W, "s": Action.WAIT, "d": Action.MOVE_E,
    "z": Action.MOVE_SW, "x": Action.MOVE_S, "c": Action.MOVE_SE,
    "g": Action.GOTO_B, "1": Action.GOTO_EXIT1, "2": Action.GOTO_EXIT2,
    "f": Action.CROSS, "r": Action.REMOVE, "t": Action.DETOUR,
    "j": Action.SUPPORT_A, "k": Action.SUPPORT_B, "l": Action.RELEASE,
    "n": Action.REQUEST_A, "m": Action.REQUEST_B,
}
GUI_HELP = """[창 조작 키]  (창을 클릭해서 선택한 뒤 누르기)
  이동      q w e / a . d / z x c   (s = 대기)
  목표 이동  g = B,  1 = 출구1,  2 = 출구2
  잔해      f = 넘기,  r = 제거,  t = 우회
  부축      j = A 부축,  k = B 부축,  l = 내려놓기
  지원 요청  n = A,  m = B
  p = 자동(규칙 정책) 켜기/끄기,  space = 일시정지/재생(자동일 때, 2초 뒤 자동 시작),  Esc = 종료
범례: 주황 고리 + R = 로봇 / 파랑 + A = 생존자 A / 청록 + B = 생존자 B / 갈색 잔해(진할수록 높은 단계) / 초록 출구 /
      노란 테두리 3×3 시야 / 빨간 점 경고 / (--hidden) 빨간 테두리 위험도"""


def _norm_key(k) -> str:
    k = (k or "").lower()
    return "space" if k == " " else k


def labeled_frame(env: RescueEnv, show_hidden: bool, cell: int = 40):
    """viz.render_rgb 위에 로봇(R)·생존자(A/B) 글자를 붙인 RGB 배열."""
    import numpy as np
    from PIL import Image, ImageDraw
    from viz import render_rgb

    img = Image.fromarray(render_rgb(env.world, robot_pos=env.robot_pos, tick=max(env.tick, 1),
                                     cell=cell, show_risk=show_hidden))
    d = ImageDraw.Draw(img)

    def tag(pos, text, color, dx):
        x, y = pos[0] * cell + dx, pos[1] * cell + 1
        d.rectangle([x - 1, y, x + 7 * len(text) + 1, y + 11], fill=(255, 255, 255))
        d.text((x, y), text, fill=color)

    tag(env.robot_pos, "R", (220, 110, 0), 1)
    for i, (name, s) in enumerate(zip("AB", env.survivors)):
        if s.active:
            tag(s.pos, name, (30, 70, 200) if i == 0 else (0, 140, 170), 12 + 10 * i)
    return np.asarray(img)


def run_gui(env: RescueEnv, auto: bool, fps: int, show_hidden: bool) -> None:
    from viz import Viewer

    viewer = Viewer(title="RescueEnv", fps=fps)
    if viewer.backend == "matplotlib":
        # matplotlib 기본 단축키(q 닫기, s 저장, f 전체화면, p 이동, g 격자 ...)가 조작 키와 겹치므로 끈다
        import matplotlib as mpl
        for k in list(mpl.rcParams):
            if k.startswith("keymap."):
                mpl.rcParams[k] = []
    print(GUI_HELP)
    total, paused, done = 0.0, False, False
    hold = fps * 2 if auto else 0                   # 자동 모드: 시작 화면 2초 유지 후 재생
    last = "시작"
    while True:
        frame = labeled_frame(env, show_hidden)
        a, b = env.survivors
        cap = (f"tick {env.tick} | {last} | A:{a.status.name} B:{b.status.name} | 보상 {total:+.2f}"
               + (" | 자동" if auto else "") + (" | 일시정지 (space로 재생)" if paused else "") + (" | 곧 시작" if hold > 0 and auto else "")
               + (f" | 종료: {env.termination.name}" if done else ""))
        if not viewer.show(frame, cap):
            break
        action = None
        for k in map(_norm_key, viewer.keys):
            if k == "escape":
                viewer.close()
                return
            if k == "p":
                auto = not auto
            elif k == "space":
                paused = not paused
            elif k in GUI_KEYS and not done:
                action = GUI_KEYS[k]
        if done:
            continue
        if hold > 0:
            hold -= 1
            continue
        if action is None and auto and not paused:
            action = rule_policy(env)
        if action is None:
            continue
        _, r, te, tr, info = env.step(action)
        total += r
        last = action.name + ("" if info["action_valid"] else "(무효)")
        print(f"tick {info['tick']}: {last}  보상 {r:+.3f}"
              + (f"  붕괴 {info['collapsed_cells']}" if info["collapsed_cells"] else "")
              + (f"  구조 {info['rescued_now']}" if info["rescued_now"] else "")
              + (f"  사망 {info['died_now']}" if info["died_now"] else ""))
        done = te or tr
        if done:
            print(describe(env, show_hidden))
            print(f"\n종료: {env.termination.name}, tick {env.tick}, 누적 보상 {total:+.3f}  (Esc로 창 닫기)")


def save_episode_gif(env: RescueEnv, path: str, fps: int, show_hidden: bool) -> None:
    """규칙 정책으로 에피소드 하나를 돌려 GIF로 저장 (아래쪽 줄에 tick·행동·상태 표시)."""
    from PIL import Image, ImageDraw

    def frame(last: str) -> Image.Image:
        img = Image.fromarray(labeled_frame(env, show_hidden))
        bar = Image.new("RGB", (img.width, 44), (250, 250, 250))
        d = ImageDraw.Draw(bar)
        a, b = env.survivors
        d.text((8, 4), f"tick {env.tick}   action {last}", fill=(0, 0, 0))
        d.text((8, 24), f"A: {a.status.name} ({a.type})   B: {b.status.name} ({b.type})", fill=(0, 0, 0))
        out = Image.new("RGB", (img.width, img.height + bar.height))
        out.paste(img, (0, 0))
        out.paste(bar, (0, img.height))
        return out

    frames = [frame("start")]
    done = False
    while not done:
        action = rule_policy(env)
        _, _, te, tr, info = env.step(action)
        frames.append(frame(action.name + ("" if info["action_valid"] else " (invalid)")))
        done = te or tr
    frames += [frames[-1]] * fps * 2                  # 마지막 장면 2초 유지
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    print(f"저장: {path}  ({len(frames)} 프레임, 종료 {env.termination.name}, tick {env.tick})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=None, help="basic / empty (지정 안 하고 --seed만 주면 랜덤 지도)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--auto", action="store_true", help="규칙 정책으로 자동 실행")
    ap.add_argument("--every", type=int, default=10, help="--auto일 때 몇 tick마다 지도 출력")
    ap.add_argument("--hidden", action="store_true", help="숨김 정보 표시 (디버깅용)")
    ap.add_argument("--gui", action="store_true", help="창으로 보기 (키보드 조작)")
    ap.add_argument("--fps", type=int, default=8, help="--gui / --gif 초당 프레임 수")
    ap.add_argument("--gif", type=str, default=None, help="규칙 정책 에피소드를 GIF로 저장할 경로")
    args = ap.parse_args()

    fixed = args.map if args.map else (None if args.seed is not None else "basic")
    env = RescueEnv(fixed_map=fixed)
    env.reset(seed=args.seed if args.seed is not None else 0)
    print(f"[A* = {'임시(fallbacks)' if USING_FALLBACK_PLANNER else 'planner.py'}, "
          f"관측 = {'임시(fallbacks)' if USING_FALLBACK_OBS else 'observations.py'}]")
    if args.gif:
        save_episode_gif(env, args.gif, args.fps, args.hidden)
        return
    if args.gui:
        run_gui(env, args.auto, args.fps, args.hidden)
        return
    print(HELP if not args.auto else "")
    print(describe(env, args.hidden))

    total = 0.0
    done = False
    while not done:
        if args.auto:
            actions = [(rule_policy(env), 1)]
        else:
            try:
                text = input("\n행동 (번호/이름, h 도움말, q 종료)> ").strip()
            except EOFError:                    # 입력을 받을 수 없는 환경 (파이프, Claude의 ! 실행 등)
                print("입력을 받을 수 없는 환경입니다. 터미널에서 직접 실행하거나 --auto / --gui를 쓰세요.")
                break
            if text in ("q", "quit", "exit"):
                break
            if text in ("h", "help"):
                print(HELP)
                continue
            if not text:
                print("행동 번호(예: 0, 5, 11)나 이름(예: goto_b, move_e, cross)을 입력하세요. 11*5 = 5번 반복")
                continue
            try:
                actions = [parse_action(text)]
            except (KeyError, ValueError):
                print("알 수 없는 행동. h로 도움말")
                continue
        for action, n in actions:
            for _ in range(n):
                _, r, te, tr, info = env.step(action)
                total += r
                if not args.auto:
                    mark = "" if info["action_valid"] else "  (무효)"
                    print(f"tick {info['tick']}: {action.name}{mark}  보상 {r:+.3f}"
                          + (f"  붕괴 {info['collapsed_cells']}" if info["collapsed_cells"] else "")
                          + (f"  구조 {info['rescued_now']}" if info["rescued_now"] else "")
                          + (f"  사망 {info['died_now']}" if info["died_now"] else ""))
                done = te or tr
                if done:
                    break
            if done:
                break
        if not args.auto or done or env.tick % args.every == 0:
            print(describe(env, args.hidden))

    print(f"\n종료: {env.termination.name}, tick {env.tick}, 누적 보상 {total:+.3f}")


if __name__ == "__main__":
    main()
