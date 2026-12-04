# changes.md

## 직접 구현·수정한 부분
- 로컬 환경(MacBook, CPU)에서 전체 파이프라인을 실행·검증하고, 실행 중 발생한 환경 오류(`datasets`/`httpx` 버전 충돌)를 보고해 `urllib` 대체 경로를 `src/data.py`에 반영함
- 초기 실행의 valid 곡선을 보고 재학습 설정(`configs/improved.yaml`, 최대 40 에폭)을 채택하고 B, C를 재학습·평가함
- 분포 이동 점검(`src/shift_check.py`)과 "코로나" 포함/제외 test 분할 분석을 실행하고, 그 결과로 초기 가설(코로나 어휘가 격차의 주원인)이 맞지 않음을 확인함
- 결과 파일과 보고서의 숫자 대조, 오류 사례 해석 검토
- 코드 구조: 정제·누수 제거·분할(`src/data.py`), 글자 어휘(`src/vocab.py`), 통계 baseline(`src/baselines.py`), (Bi)GRU 태거(`src/neural.py`), 지표(`src/metrics.py`, `src/evaluate.py`)

## 추가한 기능과 변경 이유
1. 숫자 정규화 (`vocab.normalize_digits`): 숫자 글자(0~9)를 하나로 통일. 숫자 뒤 띄어쓰기("3분기", "10조 원")는
   숫자 값이 아니라 "숫자 다음 단위어"에 좌우되므로, 희소한 숫자 글자별 임베딩을 분산시키지 않으려는 목적. 끈 변형과의 ablation은 하지 않아 효과는 검증되지 않았음.
2. 문장 길이별 성능 분석 (`src/analyze.py`): 문장이 길수록 완전일치가 떨어지는지 확인하려는 목적.
3. 빈출 오류 문자쌍 집계 (`src/analyze.py`): 어떤 글자 조합에서 반복적으로 틀리는지 확인.
4. 분포 이동 점검 (`src/shift_check.py`): valid와 test의 성능 격차 원인을 어절·글자쌍 OOV 비율과 키워드 빈도로 확인.
5. 데이터 로딩 대체 경로 (`src/data.py`): `datasets` 로딩 실패 시 `urllib`로 parquet을 직접 받음.

## 비교 실험 설계
- 분할·평가 대상(test, 문장 마지막 글자 제외)을 고정.
- C는 B에서 `bidirectional`만 false로 변경 (나머지 동일). 단, 양방향을 끄면 파라미터 수도 줄어드는 점은 한계로 남음.
- 초기 설정(`config.yaml`, 최대 15 에폭)으로 학습한 뒤, valid 곡선을 근거로 최대 40 에폭 설정(`configs/improved.yaml`)으로 재학습. 재학습 결정은 초기 실행의 test 결과를 본 뒤에 이루어졌음.

## 참고한 외부 코드·자료
- KLUE 데이터: Hugging Face `klue/klue`
- NSMC: https://github.com/e9t/nsmc
- 사용 라이브러리: PyTorch, Hugging Face `datasets`, pandas, pyarrow, PyYAML, NumPy
- 외부 저장소의 코드를 복사해 온 부분: 없음

## AI 사용 내역
- 사용 도구: Claude (Anthropic)
- 프로젝트 코드 초안 작성: `src/*.py`, `config.yaml`, `configs/*.yaml`, `run_all.sh`, `requirements.txt`
- 보고서 숫자는 `results/`, `results_v2/` 파일과 대조해 검증

## 팀원별 역할
- 개인 프로젝트
