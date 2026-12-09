# main 안의 독립 실험 실행

실험 소스는 experiments/request_cost1/에 있다. 저장소 루트의 환경·보상 코드와 혼용하지 않는다.
루트의 RUN_REQUEST_COST1.md 또는 RescueRL_Main_Colab.ipynb를 사용한다.
CLI에서는 반드시 이 실험 폴더로 이동한 뒤 requirements-colab.txt를 설치하고 실행한다.
검증 명령은 python -m pytest checks -q -o "python_files=*_checks.py" 이다.
체크 파일 이름을 바꾼 것은 루트 main의 테스트를 자동 수집할 때 서로 다른 환경을 혼용하지 않도록 하기 위함이다.
원본 테스트의 내용과 환경/학습/관측/정책 코드는 그대로 보존했다.
