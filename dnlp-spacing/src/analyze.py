import argparse
import random
import re
from collections import Counter

from . import metrics
from .common import get_paths, load_config, read_texts, text_to_chars_labels
from .models import load_predictor
from .vocab import Vocab

BINS = [(0, 10), (11, 20), (21, 30), (31, 50), (51, 10**6)]


def render(chars, gold, pred):
    out = []
    for i, c in enumerate(chars):
        out.append(c)
        if i == len(chars) - 1:
            break
        g, p = gold[i], pred[i]
        out.append(" " if g == p == 1 else "⊘" if g == 1 else "＋" if p == 1 else "")
    return "".join(out)


def tags(chars, vocab):
    s = "".join(chars)
    t = []
    if any(c.isdigit() for c in chars): t.append("숫자")
    if re.search(r"[A-Za-z]", s): t.append("영문")
    if re.search(r"[^\w가-힣]", s): t.append("기호")
    if any(vocab.is_unk(c) for c in chars): t.append("UNK글자")
    if len(chars) <= 10: t.append("짧은문장")
    return ",".join(t) or "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", default="B")
    ap.add_argument("--split", default="test", choices=["valid", "test", "ood"])
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths = get_paths(cfg)
    vocab = Vocab.load(paths["vocab"])
    texts = read_texts(paths, args.split)
    data = [text_to_chars_labels(t) for t in texts]
    preds = load_predictor(args.model, paths).predict_chars([c for c, _ in data])
    m = metrics.evaluate([y for _, y in data], preds)

    L = [f"# 오류 분석 — 모델 {args.model}, `{args.split}` 분할\n",
         f"전체: Accuracy {m['accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f}, 띄움 F1 {m['space_f1']:.4f}, "
         f"문장 완전일치 {m['exact_match']:.4f}  \n혼동: {m['confusion']}\n",
         "## 1. 문장 길이별 성능\n", "| 글자 수 | 문장 수 | Accuracy | 띄움 F1 | 완전일치 |", "|---|---|---|---|---|"]
    for lo, hi in BINS:
        idx = [i for i, (c, _) in enumerate(data) if lo <= len(c) <= hi]
        if not idx:
            continue
        mb = metrics.evaluate([data[i][1] for i in idx], [preds[i] for i in idx])
        label = f"{lo}-{hi}" if hi < 10**6 else f"{lo}+"
        L.append(f"| {label} | {len(idx)} | {mb['accuracy']:.4f} | {mb['space_f1']:.4f} | {mb['exact_match']:.4f} |")

    # 빈출 오류 문자쌍
    cnt = Counter()
    for (chars, gold), p in zip(data, preds):
        for i in range(len(chars) - 1):
            if gold[i] != p[i]:
                cnt[(chars[i] + chars[i + 1], "놓침(FN)" if gold[i] == 1 else "오삽입(FP)")] += 1
    L += ["\n## 2. 빈출 오류 문자쌍 Top 10\n", "| 문자쌍 | 유형 | 횟수 |", "|---|---|---|"]
    for (pair, typ), n in cnt.most_common(10):
        L.append(f"| `{pair}` | {typ} | {n} |")

    # 오류 사례 선정
    errs = []
    for i, ((chars, gold), p) in enumerate(zip(data, preds)):
        n_err = sum(g != q for g, q in zip(gold[:-1], p[:-1]))
        if n_err:
            errs.append((i, n_err))
    readable = sorted([e for e in errs if len(data[e[0]][0]) <= 40], key=lambda e: (-e[1], e[0]))
    worst = readable[: args.n // 2]
    rest = [e for e in errs if e not in worst]
    rng = random.Random(cfg["seed"])
    picked = worst + rng.sample(rest, min(args.n - len(worst), len(rest)))
    L += [f"\n## 3. 오류 사례 {len(picked)}개 (오류 문장 총 {len(errs)}개 중)\n",
          "범례: `⊘`=놓친 띄어쓰기, `＋`=잘못 넣은 띄어쓰기\n",
          "| # | 정답 | 예측(오류 표시) | 오류 수 | 자동 태그 | 가능한 원인 (직접 작성) |", "|---|---|---|---|---|---|"]
    for k, (i, n_err) in enumerate(picked, 1):
        chars, gold = data[i]
        L.append(f"| {k} | {texts[i]} | {render(chars, gold, preds[i])} | {n_err} | {tags(chars, vocab)} | TODO |")
    out = paths["results_dir"] / f"error_analysis_{args.model}_{args.split}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
