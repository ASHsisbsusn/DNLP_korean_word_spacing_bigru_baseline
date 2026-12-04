#!/usr/bin/env bash
set -euo pipefail
CFG=${1:-config.yaml}

python -m src.data     --config "$CFG"                     # ① 데이터 준비 (다운로드·정제·분할)
python -m src.vocab    --config "$CFG"                     # ② 어휘 구축 (train 에서만)
for m in A0 A B C; do python -m src.train --config "$CFG" --model $m; done   # ③ 학습
python -m src.evaluate --config "$CFG" --split valid       # ④ 설정 선택용 비교 (valid)
python -m src.evaluate --config "$CFG" --split test        # ④ 최종 평가 (test, 1회)
python -m src.evaluate --config "$CFG" --split ood || true # 구어체 일반화(참고용, ood 사용 시)
python -m src.analyze  --config "$CFG" --model B --split test   # ⑤ 오류 분석
python -m src.predict  --config "$CFG" --models A B C --file examples/new_inputs.txt
