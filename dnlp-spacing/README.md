# 한국어 띄어쓰기 교정 (Korean Word Spacing Restoration)

딥러닝자연어처리 프로젝트 — 공백이 제거된 한국어 문장에서 각 글자 뒤에 공백이 있어야 하는지를 예측합니다.

```
입력  아버지가방에들어가신다
출력  아버지가 방에 들어가신다
```

## 1. 태스크와 데이터

| 항목 | 내용 |
|---|---|
| 태스크 | 글자 단위 이진 태깅 (1 = 이 글자 뒤에 공백, 0 = 붙임). 문장 마지막 글자는 항상 0이므로 학습·평가에서 제외 |
| 주 데이터 | [KLUE-YNAT](https://huggingface.co/datasets/klue/klue) 뉴스 제목 (Hugging Face `klue/klue`, `ynat`). 라벨(주제)은 쓰지 않고 제목 텍스트의 공백만 사용 |
| 분할 | test = 공식 validation / train·valid = 공식 train을 seed 42로 90:10 분할 |
| 일반화 평가 | [NSMC](https://github.com/e9t/nsmc) 공식 test 중 5,000문장 (구어체, 학습·설정 선택에 미사용) |
| 정제 | 빈 문장 제거, 공백 정규화, 5~100글자·2어절 이상만 사용, 공백만 다른 변형 및 중복 제거, train↔test 겹침 제거 |

최종 문장 수: train 41,089 / valid 4,565 / test 9,102 / ood 5,000 (단계별 제거 개수는 `results/data_stats.md`).
원본 데이터는 저장소에 포함하지 않으며 `python -m src.data`가 자동으로 내려받습니다
(`datasets` 로딩이 실패하면 `urllib` 대체 경로로 parquet을 직접 받습니다).

## 2. 설치 및 실행

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash run_all.sh            # 초기 설정(config.yaml) 전체 파이프라인
```

단계별 실행 (초기 설정, `config.yaml`):

```bash
python -m src.data     --config config.yaml                    # 데이터 준비
python -m src.vocab    --config config.yaml                    # vocab.json 생성 (train에서만)
python -m src.train    --config config.yaml --model A0         # A0 | A | B | C
python -m src.evaluate --config config.yaml --split valid      # 설정 선택용
python -m src.evaluate --config config.yaml --split test       # 최종 평가 (1회만)
python -m src.analyze  --config config.yaml --model B --split test
python -m src.shift_check --config config.yaml --keywords 코로나19 코로나   # 분포 이동 점검
python -m src.predict  --config config.yaml --models A B C --text "아버지가방에들어가신다"
python -m src.predict  --config config.yaml --models A B C --file examples/new_inputs.txt
```

### 최종 모델 B, C (더 오래 학습한 설정, `configs/improved.yaml`)

초기 설정(최대 15 에폭)에서 valid가 끝까지 오르고 있어 최대 40 에폭(patience 5)으로 재학습했습니다.
데이터와 `vocab.json`은 위 단계(`src.data`, `src.vocab`)로 만든 것을 그대로 공유하고,
결과만 `results_v2/`에 분리해 저장합니다. A0, A는 `config.yaml`로 학습합니다.

```bash
python -m src.train    --config configs/improved.yaml --model B
python -m src.train    --config configs/improved.yaml --model C
python -m src.evaluate --config configs/improved.yaml --split valid --models B C
python -m src.evaluate --config configs/improved.yaml --split test  --models B C
python -m src.evaluate --config configs/improved.yaml --split ood   --models B C
```

파이프라인 동작 점검(NSMC 일부, 수 분 이내): `bash run_all.sh configs/smoke_nsmc.yaml`
(점검용이며 실험 결과로 쓰지 않습니다.)

## 3. 어휘 구축

글자(음절) 단위 토큰화, train에서만 빈도 집계, 최소 빈도 2(미만은 `<UNK>`), `<PAD>=0`, `<UNK>=1`.
어휘 크기 1,537, validation OOV 토큰 비율 0.034%.
추가 기능으로 모든 숫자 글자를 `0`으로 통일합니다(`vocab.normalize_digits`; 끈 변형과의 ablation은 하지 않았음).
문장→토큰→ID 예시와 OOV 비율은 `results/vocab_report.md`, 어휘는 `vocab.json`입니다.

## 4. 모델과 비교 실험

| 이름 | 모델 | 비고 |
|---|---|---|
| A0 | 다수 클래스 (항상 붙임) | 과제의 다수 클래스 기준선 |
| A | 문자 bigram 통계 | 두 글자 사이 공백 비율 > 0.5 → 띄움, 관측 부족 시 백오프 |
| **B** | 글자 임베딩(128) + 2층 BiGRU(128) + 선형층 | 선택 모델 (691,842 파라미터) |
| C | B에서 양방향 → 단방향만 변경 | 한 요인(오른쪽 문맥 사용 여부) 비교 (395,138 파라미터) |

평가 지표: 경계 단위 Accuracy, macro-F1, 띄움 클래스 P/R/F1, 문장 완전일치, 혼동 행렬.
설정 선택은 valid를 기준으로 했습니다(아래 실험 절차 참고).

## 5. 결과

최종 결과 (B, C = `configs/improved.yaml`; A0, A = `config.yaml`; 단일 seed 42):

| 모델 | valid macro-F1 | test Accuracy | test macro-F1 | test 띄움 F1 | test 문장 완전일치 | ood macro-F1 |
|---|---|---|---|---|---|---|
| A0 다수 클래스 | 0.4213 | 0.7345 | 0.4235 | 0.0000 | 0.0000 | 0.4303 |
| A 문자 bigram | 0.8529 | 0.8538 | 0.8035 | 0.7040 | 0.0483 | 0.7401 |
| **B BiGRU (양방향)** | **0.9320** | **0.9169** | **0.8949** | **0.8469** | **0.2348** | **0.7972** |
| C 단방향 | 0.8061 | 0.8151 | 0.7600 | 0.6450 | 0.0319 | 0.6912 |

상세 표: `results/comparison_*.md`(A0, A 포함 초기 설정), `results_v2/comparison_*.md`(최종 B, C).

실험 절차: 처음에는 최대 15 에폭(patience 3)으로 B, C를 학습했고(test macro-F1: B 0.8925, C 0.7559),
이때 valid가 끝까지 오르고 있어 최대 40 에폭(patience 5)으로 재학습했습니다. 재학습 설정은 valid 기준으로
선택했지만, 초기 실행의 test 결과를 이미 본 뒤에 결정했습니다. 개선폭(B +0.0024)은 에폭 간 변동과 같은 자릿수여서
유의한 개선이라고 주장하지 않습니다.

- 오류 분석 10개: `results/error_analysis_B_test.md` (초기 실행 B 기준, 원인은 추정)
- 새 입력 5개의 예측: `results/new_inputs.md` (초기 실행 모델, 입력 문장은 `examples/new_inputs.txt`)
- 분포 이동 점검(valid vs test OOV 비율): `results/shift_check.md`

## 6. 저장소 구조

```
config.yaml  vocab.json  requirements.txt  run_all.sh  README.md  changes.md  train_v2.log
configs/   improved.yaml (최종 B, C 설정)  smoke_nsmc.yaml (동작 점검용)
examples/  new_inputs.txt
src/       common.py data.py vocab.py baselines.py neural.py models.py
           train.py evaluate.py analyze.py predict.py metrics.py shift_check.py
results/     초기 설정 결과 (A0, A, 초기 B, C), 오류 분석, 새 입력, 분포 이동 점검
results_v2/  최종 B, C 결과
```

## 7. 재현성

- seed 42 고정(`config.yaml`, `configs/improved.yaml`): 데이터 분할, 모델 초기화, DataLoader 셔플. cuDNN deterministic 설정.
- GPU/드라이버가 다르면 소수점 수준의 차이가 날 수 있습니다.
- 모델 파일은 업로드하지 않습니다. 위 `src.train` 명령으로 재학습하세요(CPU 기준 B는 에폭당 약 40~50초, 최대 40 에폭).

## 8. 알려진 한계

- 뉴스 제목은 짧고 문체가 한정적이며 축약어·기호가 많습니다.
- 공식 test가 train과 다른 분포로 보여(어절 OOV 비율 valid 23.3% vs test 37.3%) valid 점수가 낙관적입니다.
- 구어체(NSMC) 정답 공백은 작성자가 띄어쓰기를 무시한 경우가 많아 **정답 자체에 노이즈**가 있습니다.
- 띄어쓰기 규범상 허용되는 대안 표기(예: "10억원"/"10억 원")는 오답으로 채점됩니다.
- 단일 seed, B와 C의 파라미터 수 차이, 숫자 정규화 ablation 미수행.
