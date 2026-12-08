# 분석 로그와 정보 경계

`episode_logging.py`를 사용한다. `logging.py`라는 파일명은 Python 표준 로깅 모듈을 가리므로 사용하지 않는다.
로그는 기본 gzip JSONL이고 한 줄에 reset 또는 한 tick을 저장한다.
학습 시 training_ticks.jsonl.gz, 평가 시 정책별 ticks.jsonl.gz에 쓴다.
`--no-tick-log`로 대용량 로그만 끌 수 있으며 평가 집계는 계속 저장된다.
5M tick 전체 로그는 크기가 클 수 있다. 해당 옵션 사용 여부를 실험 메타데이터와 함께 보관한다.

| 항목 | 저장 내용 |
| --- | --- |
| reset | 시나리오 seed, 최초 145차원 관측, 최초 공개 상태, 숨김 분석 정보 |
| tick | episode·seed·tick, 행동 전/후 145차원 관측, 행동 번호·유효 여부, 보상 합·항목별 보상 |
| before / after | 공개 위치·상태, 로봇 이동 여부, 생존자별 이동 결과, 작업 종류·진행도, 현재 경고·지형, 지원 요청 상태 |
| events | 요청·도착·인계 구조·출구 구조, 부축 시작/해제, 붕괴 후 잔해 단계, 잔해 한 단계 제거 완료 |
| collapsed_cells / died_now / rescued_now | 해당 tick 붕괴 좌표, 생존자 사망 및 원인, 구조 인덱스 |
| hidden | 실제 생존자 유형, 실제 위험도 전체 배열, 실제 지원 지연 D, 실제 위치·상태, B 발견 여부, 로봇 생존, 생존자별 구조 tick·사망 원인 |
| 종료 | terminated/truncated, 종료 사유, episodes.json 및 CSV의 구조 인원·소요 tick·지원 요청·인계 구조·구조 시각 |

생존자 이동 결과는 `0=기회 없음, 1=시도 실패, 2=성공`이다. 같은 칸에 있거나 넘기 진행 중인 tick은 이동 추첨 기회가 없다.
부축 전환은 events와 before/after 상태로 추적한다. 구조·사망으로 인한 부축 종료도 상태 변화로 확인한다.
잔해 제거 중단/재개는 REMOVE 행동, 작업 진행도, 제거 완료 이벤트로 추적한다.
경고는 매 tick 3×3 채널에만 기록되며 실제 위험도는 hidden에만 있다.

기존 RescueEnv의 반환 튜플 형식은 그대로다. StepInfo에 **events** 목록만 추가했다.
`env._hidden_info()`의 기존 분석용 dict에 risk_snapshot, rescue_ticks, death_causes를 추가했다.
Gymnasium 래퍼는 **hidden과 events를 info에서 제거**하고 분석 로그 내부에서만 소비한다.
학습 모델은 관측 배열만, 규칙 정책은 PublicView만 받는다. 규칙 정책에 env/world/info를 전달하지 않는다.
정책의 입력 이력을 분석할 때 stack은 직전 k개 관측으로, LSTM은 같은 reset 경계로 재구성할 수 있다.

기존 환경이 로봇 사망 tick에 직전 PublicView를 반환하는 동작도 유지한다.
해당 tick의 정확한 시각·사망은 tick/termination/hidden으로 읽고, after의 오래된 view.tick을 시간으로 사용하지 않는다.
