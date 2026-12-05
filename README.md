# Reinforcement-Learning
2026-2 RL 프로젝트: 건물 붕괴 환경에서 생존자 2명을 구조하는 로봇 에이전트

## 설치
```
pip install -r requirements.txt
```

## ① 지도·붕괴·시야 (world, generation, hazards, visibility, randomness)
| 함수 | 용도 |
| --- | --- |
| `generate_scenario(seed=...)` | 시나리오 생성 (같은 seed → 같은 지도) |
| `make_fixed_world("basic")` | 고정 테스트 지도 (`"basic"`, `"empty"`) |
| `advance_hazards(world, tick, protected_cells)` | 위험도·붕괴 갱신, 이번 tick 붕괴 칸 반환 |
| `sense_terrain(world, robot_pos, tick)` | 로봇 3×3 관측 (숨김 정보 없음) |
| `visible_cells(world, robot_pos)` | 보이는 칸 목록 (B 발견 판정용) |
| `next_survivor_cell(world, survivor_pos, robot_pos)` | 생존자가 따라갈 다음 칸 |
| `can_move(world, pos, dir)` | 벽·대각선 모서리 기준 이동 가능 여부 (모든 모듈 공용) |
| `lower_debris(world, pos)` | 잔해 한 단계 감소 (제거 완료 시 ②가 호출) |

- 좌표: `(x, y)`, x는 오른쪽·y는 아래쪽. 배열은 `grid[y, x]`
- 지도: 바깥 벽 포함 17×17 (벽 안쪽 15×15)
- `World`의 `risk`, `survivor_type`은 숨김 정보이므로 정책 입력에 넣지 않는다
- 넘기 시간 상수(`ENTER_TICKS`, `CROSS_EXTRA_TICKS`, `CROSS_TICKS`, `cell_entry_cost`)는 `world.py`에만 정의한다

## ② 이동·구조·환경 통합 (env, movement, tasks, support, rewards, contracts)
```python
from env import RescueEnv
from contracts import Action

env = RescueEnv()                        # 랜덤 지도. RescueEnv(fixed_map="basic")이면 고정 지도
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(Action.GOTO_B)
print(env.render())                      # 텍스트 지도
```

| 파일 | 내용 |
| --- | --- |
| `contracts.py` | 공통 규격: 행동 번호(0~19), 상태 enum, `EnvConfig`(규칙 상수), `PublicView`, `StepInfo` |
| `env.py` | `RescueEnv` — `reset()`, `step()`, 공개 정보(`PublicView`)와 `target_cell` 계산 |
| `movement.py` | 직접·목표 이동, 동행 거리 제약, 부축 이동, 생존자 추종 |
| `tasks.py` | 넘기·제거·우회·부축 |
| `support.py` | 지원 요청·도착·인계 |
| `rewards.py` | 보상 (구조 +10, 둘 다 구조 +10, tick당 -1/300, 요청 -1) |
| `fallbacks.py` | ③의 `planner.py`·`observations.py`가 생기기 전까지 쓰는 임시 A*·관측 인코더 |
| `play.py` | 직접 조작·규칙 정책 실행 디버깅 도구 |

`step()` 처리 순서 (1 step = 1 tick)
1. tick + 1 → 위험도·붕괴 갱신, 붕괴 칸의 생존자 사망
2. 로봇 칸이 붕괴했으면 즉시 종료
3. 로봇 행동 → B 발견·합류 → 동행 생존자 추종
4. 지원팀 도착·인계
5. 출구 구조 → 300 tick 미구조 중상자 사망 → 종료 판정 (600 tick이면 truncated)
6. 보상, 다음 관측

주요 규칙 (자세한 내용은 `contracts.py` 4장)
- 규칙상 불가능한 행동은 아무 일 없이 1 tick 소비 (`info["action_valid"] == False`)
- 합류: 로봇이 B와 같은 칸에 들어가면 자동으로 동행
- 동행 생존자는 로봇이 멈춰 있어도 매 tick 로봇 쪽으로 이동 시도. 2칸 넘게 떨어지게 되는 로봇 이동은 막힘
- `target_cell`: 넘기·제거·우회가 적용되는 칸 = 로봇이 가려던 방향의 칸 (목표 이동 중이면 A*의 다음 칸)
- 넘기: 진입 1 tick → 잔해 칸 위에서 1단계 2 / 2단계 5 tick → 나가기 1 tick. 잔해 칸으로 일반 이동은 불가
  - 넘는 중: 넘기 = 진행, 원래 칸 방향 이동 = 취소(복귀), 그 외 행동 = 무시
  - 생존자가 혼자 넘는 중에 부축을 시작하면 남은 넘기를 로봇이 이어받음
- 제거: 상하좌우 칸만, 진행량 보존, 부축 중에는 불가 (1→0 3, 2→1 2, 3→2 4 tick)
- 부축: 같은 칸의 동행 생존자, 전환 1 tick, 실패하면 로봇과 함께 제자리
- 지원: 합류한 생존자만, 1회. 요청 tick + D에 도착, 다음 tick 인계 = 구조

③ 연결
- 저장소 최상위에 `planner.py`(`plan_next_cell(view, goal_pos, excluded_cells)`)와 `observations.py`(`encode_observation(view)`)를 만들면 env가 자동으로 그쪽을 쓴다
- 두 함수는 `PublicView`만 받는다. `env.world`(숨김 정보 포함)는 정책 코드에서 쓰지 않는다
- 현재 어느 구현을 쓰는지: `import env; print(env.USING_FALLBACK_PLANNER, env.USING_FALLBACK_OBS)`
- 숨김 정보(생존자 유형, D 등)는 `info["hidden"]`에만 있다 — 분석·로그 전용

## 실행
```
python -m pytest -q                   # 테스트
python viz.py --seed 0                # 지도와 붕괴 진행을 창으로 보기
python visibility.py --seed 0         # 시작 시 로봇이 받는 정보 출력
python generation.py --n 300          # 생성 통계

python play.py                        # 환경 직접 조작 (행동 번호/이름 입력)
python play.py --gui                  # 창에서 키보드로 조작
python play.py --gui --auto --seed 0  # 규칙 정책 에피소드를 창으로 보기
python play.py --gif out.gif --seed 0 # 규칙 정책 에피소드를 GIF로 저장
```