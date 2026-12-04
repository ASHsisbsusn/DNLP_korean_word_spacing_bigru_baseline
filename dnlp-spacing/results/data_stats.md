# 데이터 준비 기록

- 출처(source): `klue_ynat`
- seed: 42
- test = 공식 평가 분할, train/valid = 공식 train 을 무작위 분할

## 정제 단계별 개수

| 단계 | 공식 train | 공식 평가(test) |
|---|---|---|
| raw | 45678 | 9107 |
| empty_removed | 0 | 0 |
| length_or_word_filtered | 10 | 4 |
| duplicate_removed | 14 | 1 |
| kept | 45654 | 9102 |
| train에서 test와 겹쳐 제거 | 0 | - |

## 최종 분할

| 분할 | 문장 수 | 평균 글자 수 | 공백 비율(경계 중 공백) |
|---|---|---|---|
| train | 41089 | 21.76 | 0.2702 |
| valid | 4565 | 21.74 | 0.2719 |
| test | 9102 | 21.62 | 0.2655 |
| ood | 5000 | 27.6 | 0.2448 |
