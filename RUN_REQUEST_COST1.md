# main의 실험 실행 안내

이 배포물은 main 루트의 기존 파일을 수정하지 않고, 현재 Request cost 1 실험에 필요한 모든 소스를
experiments/request_cost1/에 추가한다. main의 curriculum.py/shaping.py/환경과는 별도 버전이다.
실험 코드 기준은 experiment/request-cost-1의 34a20c2 커밋이며 새 엔트로피 옵션을 보존한다.

## GitHub 업로드

1. 저장소에서 main을 선택한다.
2. Add file → Upload files를 누른다.
3. RescueRL_main_upload.zip을 풀고 내용물인 experiments 폴더, RescueRL_Main_Colab.ipynb,
   RUN_REQUEST_COST1.md를 올린다. 바깥 압축 해제 폴더를 한 겹 추가하지 않는다.
4. 업로드 목록에 experiments/request_cost1/train.py가 보이는지 확인한다.
5. 권한이 있으면 main에 커밋하거나, main을 기준으로 새 브랜치에 올려 base=main인 PR을 만든다.

현재 main에 있는 train.py/env.py/models.py/README.md는 이 묶음에 포함되지 않으며 덮어쓰지 않는다.
기존 루트에서 python train.py를 실행하면 원래 main 버전이 실행된다.
이번 실험을 실행하려면 아래 경로 또는 새 노트북을 사용한다.

## 로컬 또는 서버에서 바로 실행

```bash
cd experiments/request_cost1
python -m pip install -r requirements-colab.txt
python -m pytest checks -q -o "python_files=*_checks.py"
```

동작 확인용 짧은 실행:

```bash
python colab_train.py --kind ppo --seed 1 --timesteps 200 --epochs 1 --eval-freq 100 --eval-limit 1 --progress-freq 100 --b-join-reward 1 --request-cost 1 --ent-coef 0 --device cpu --output runs/smoke/ppo
python colab_train.py --kind stack --stack 8 --seed 1 --timesteps 200 --epochs 1 --eval-freq 100 --eval-limit 1 --progress-freq 100 --b-join-reward 1 --request-cost 1 --ent-coef 0 --device cpu --output runs/smoke/stack
python colab_evaluate.py --models runs/smoke/ppo/final.zip runs/smoke/stack/final.zip --limit 3 --output results/smoke
```

300만 본 학습 예시(실제 실험의 엔트로피 계수에 맞춰 --ent-coef를 지정):

```bash
python colab_train.py --kind ppo --seed 1 --timesteps 3000000 --eval-freq 300000 --b-join-reward 1 --request-cost 1 --ent-coef 0 --device cpu --no-tick-log --output runs/full/ppo/seed-1
```

Stack은 --kind stack --stack 8로 같은 조건을 사용한다. 0.03 실험은 --ent-coef 0.03을 명시한다.
기존 출력 폴더에는 덮어쓰지 않는다. 모델 ZIP만으로 정확한 이어 학습은 지원하지 않는다.
이전 실험의 실제 엔트로피 설정을 확인하기 전에 보고서에 0.03을 적용했다고 단정하지 않는다.

## Colab

RescueRL_Main_Colab.ipynb를 Colab에서 열고 위에서부터 실행한다.
첫 셀이 main을 clone한 뒤 experiments/request_cost1 폴더를 선택하므로 코드 ZIP을 따로 업로드할 필요 없다.
단, GitHub main에 이 배포물의 파일을 먼저 올려야 한다.

런타임 패키지 설치, 테스트, Drive 연결, 설정, 짧은 동작 확인 순서로 실행한다.
본 학습은 RUN_FULL_TRAINING=True로 직접 시작한다. 기본은 비활성이다.

## 테스트 경로

main 루트에서 python -m pytest -q를 실행하면 기존 main 테스트를 실행한다.
독립 실험 테스트는 checks/*_checks.py로 이름만 옮겼다. 기존 테스트 내용은 그대로다.
루트 자동 수집에서 서로 다른 버전의 env/models를 섞어 불러오지 않도록 분리한 것이다.
실험 폴더에서 위의 명시적인 checks 검증 명령으로 실행한다.

모든 실행 의존 Python, seeds/검증·최종 JSON, requirements 및 실행 도구를 포함한다.
학습 없이 기존 결과를 바로 재평가하려면 각 실행의 best.zip과 metadata.json도 별도 제공한다.
훈련 로그/모델은 이 소스 묶음에 포함하지 않는다.

## 이번 묶음의 로컬 실행 검증

- 기존 main 파일은 바이트 단위 동일. main 테스트: 75 passed in 9.53s.
- 독립 실험 테스트: 69 passed in 33.03s.
- 새 노트북의 일반 실행 셀에서 PPO/Stack 각각 200 tick 학습, 모델 저장/재로드 및 공통 3개 검증 시나리오 평가 완료.
- git clone/Colab 설치/Drive 인증/GPU 자체는 직접 실행하지 않았으며 로컬 CPU 검증이다.
- 이번 작업에서 새 300만/500만 본 학습을 시작하지 않았고 GitHub 원격 파일은 수정하지 않았다.
