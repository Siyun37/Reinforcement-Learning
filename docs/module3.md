# ③ 담당 구현: 경로 계획·관측·학습·평가·분석 로그

이 제출은 최초 ③ 구현과 로그 처리 속도 패치를 포함한다.
이후 실험한 v2 탐색 설정·행동 마스킹·진단 기능은 포함하지 않는다.
현재 연구 비교 대상은 현재 관측 PPO와 8프레임 PPO이며, 이전 구현의 Recurrent/규칙 정책 보조 코드는 호환성 유지용으로 남아 있다. 비교 실험에는 실행하지 않는다.

## 실행

Python 3.12 환경에서 프로젝트 루트에 설치한다.

```bash
python -m pip install -r requirements-training.txt
python -m pytest -q
```

아래는 16 tick 동작 확인용이며 본 학습이 아니다. 각 출력 폴더는 새 경로를 사용한다.

```bash
python train.py --kind ppo --seed 0 --timesteps 16 --n-steps 8 --batch-size 8 --epochs 1 --eval-freq 8 --eval-limit 1 --output runs/smoke/ppo/seed-0
python train.py --kind stack --stack 8 --seed 0 --timesteps 16 --n-steps 8 --batch-size 8 --epochs 1 --eval-freq 8 --eval-limit 1 --output runs/smoke/stack/seed-0
python evaluate.py --models runs/smoke/ppo/seed-0/final.zip runs/smoke/stack/seed-0/final.zip --limit 3 --output results/smoke
```

실행 검증은 알고리즘이 구조 전략을 학습했다는 성능 검증과 구분한다.
기존 PPO seed 1의 5M 결과는 두 명 구조 성공률이 낮았고 무효 행동 반복이 확인됐다.
같은 설정의 본 학습을 무조건 확대하는 것을 권장하지 않는다.

## 파일과 환경 연결

- planner.py: 공개 현재 3×3, 목표, 지도 경계, 우회 목록으로 다음 한 칸을 계획.
- observations.py: 공통 145차원 float32. Stack 8은 1,160차원. docs/observations.md에 순서·범위 명세.
- gym_env.py, models.py, train.py: Gymnasium 연결 및 PPO/Stack 학습·저장.
- evaluate.py, scenarios.py, seeds/: 검증 500 / 최종 1,000개의 공통 시나리오 평가.
- episode_logging.py: 분석 전용 상세 로그. 실제 유형·위험도·지원 지연은 정책 관측에서 제외.
- summarize.py: 학습 seed 간 결과 집계. policies.py는 평가기의 기존 보조 의존성이라 함께 포함한다.
- tests/test_module3.py, tests/test_logging_speed.py: 통합·재현성·학습/저장 및 로그 검증.

기존 파일 중 contracts.py와 env.py는 분석용 이벤트 필드와 계측을 추가했다.
이동·넘기·제거·지원·보상·종료 규칙 및 reset/step의 기존 반환 형식은 유지한다.
잔해를 향한 직접 이동은 target_cell 지정에 사용되며, 3단계 잔해도 지정 후 REMOVE할 수 있다.
①·②가 이 두 파일을 추가 수정했다면 전체 파일을 덮어쓰지 말고 차이를 병합해야 한다.

기존 .gitignore에 다음 두 줄을 추가한다.

```gitignore
runs/
results/
```

모델 ZIP·학습 로그·캐시·가상환경은 소스 변경과 분리해서 관리한다.
