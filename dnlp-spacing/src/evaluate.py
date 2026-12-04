import argparse
import json

from . import metrics
from .common import get_paths, load_config, read_texts, text_to_chars_labels
from .models import DESCRIPTIONS, load_predictor


def evaluate_model(name, paths, texts):
    pred = load_predictor(name, paths)
    tr = [text_to_chars_labels(t) for t in texts]
    return metrics.evaluate([y for _, y in tr], pred.predict_chars([c for c, _ in tr]))


def write_table(res, split, path):
    lines = [f"# 비교 실험 결과 — `{split}` 분할\n",
             "| 모델 | 설명 | Accuracy | macro-F1 | 띄움 P | 띄움 R | 띄움 F1 | 문장 완전일치 |",
             "|---|---|---|---|---|---|---|---|"]
    for name in ("A0", "A", "B", "C"):
        if name in res:
            m = res[name]
            lines.append(f"| {name} | {DESCRIPTIONS[name]} | {m['accuracy']:.4f} | **{m['macro_f1']:.4f}** | "
                         f"{m['space_precision']:.4f} | {m['space_recall']:.4f} | {m['space_f1']:.4f} | "
                         f"{m['exact_match']:.4f} |")
    any_m = next(iter(res.values()))
    lines.append(f"\n문장 {any_m['n_sentences']}개, 평가 경계 {any_m['n_boundaries']}개 "
                 "(문장 마지막 글자 제외).\n\n## 혼동 행렬 (경계 단위)\n")
    lines += ["| 모델 | TN(붙임 정답) | FP(잘못 띄움) | FN(놓친 띄움) | TP(띄움 정답) |", "|---|---|---|---|---|"]
    for name in ("A0", "A", "B", "C"):
        if name in res:
            c = res[name]["confusion"]
            lines.append(f"| {name} | {c['TN']} | {c['FP']} | {c['FN']} | {c['TP']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", default="valid", choices=["valid", "test", "ood"])
    ap.add_argument("--models", nargs="+", default=["A0", "A", "B", "C"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths = get_paths(cfg)
    if args.split == "test":
        print("※ test 는 최종 보고용입니다. 이 결과를 보고 설정을 바꾸지 마세요.")

    split_file = paths["processed"] / f"{args.split}.jsonl"
    if not split_file.exists():
        print(f"[skip] {split_file} 없음 — 이 설정에서는 '{args.split}' 분할을 만들지 않았습니다.")
        return
    texts = read_texts(paths, args.split)
    out_json = paths["results_dir"] / f"metrics_{args.split}.json"
    res = json.loads(out_json.read_text()) if out_json.exists() else {}
    for name in args.models:
        res[name] = evaluate_model(name, paths, texts)
        m = res[name]
        print(f"[{args.split}] {name}: acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f} "
              f"space-F1={m['space_f1']:.4f} EM={m['exact_match']:.4f}")
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_table(res, args.split, paths["results_dir"] / f"comparison_{args.split}.md")


if __name__ == "__main__":
    main()
