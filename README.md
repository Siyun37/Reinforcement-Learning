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

## 실행
```
python -m pytest -q                   # 테스트
python viz.py --seed 0                # 지도와 붕괴 진행을 창으로 보기
python visibility.py --seed 0         # 시작 시 로봇이 받는 정보 출력
python generation.py --n 300          # 생성 통계
```

## Request cost 1 experiment

Both runs use observed-wall memory in A*, a one-time B join reward of +1, and a support request cost of 1. Evaluate every 25,000 training ticks on the same 50 validation scenarios.

~~~powershell
python train.py --kind ppo --seed 1 --timesteps 100000 --eval-freq 25000 --eval-limit 50 --device cpu --no-tick-log --b-join-reward 1 --request-cost 1 --output runs/ppo-cost1
python train.py --kind stack --stack 8 --seed 1 --timesteps 100000 --eval-freq 25000 --eval-limit 50 --device cpu --no-tick-log --b-join-reward 1 --request-cost 1 --output runs/stack-cost1
~~~
