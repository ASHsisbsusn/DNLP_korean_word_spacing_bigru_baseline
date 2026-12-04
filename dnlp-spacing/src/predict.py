import argparse

from .common import clean_text, get_paths, load_config, restore, strip_spaces, to_chars
from .models import load_predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--models", nargs="+", default=["B"])
    ap.add_argument("--text")
    ap.add_argument("--file")
    args = ap.parse_args()
    paths = get_paths(load_config(args.config))
    predictors = {m: load_predictor(m, paths) for m in args.models}

    if args.text:
        chars = to_chars(args.text)
        print(f"입력(공백 제거): {''.join(chars)}")
        for m, p in predictors.items():
            print(f"[{m}] {restore(chars, p.predict_chars([chars])[0])}")
    if args.file:
        golds = [clean_text(l) for l in open(args.file, encoding="utf-8")
                 if l.strip() and not l.startswith("#")]
        rows = ["# 새 입력 예측 (기능 시연용, test 점수에 포함하지 않음)\n",
                "| # | 입력(공백 제거) | 정답 | " + " | ".join(f"{m} 예측" for m in predictors) + " |",
                "|---|---|---|" + "---|" * len(predictors)]
        for i, gold in enumerate(golds, 1):
            chars = list(strip_spaces(gold))
            cells = []
            for m, p in predictors.items():
                out = restore(chars, p.predict_chars([chars])[0])
                cells.append(f"{out} {'✅' if out == gold else '❌'}")
            rows.append(f"| {i} | {''.join(chars)} | {gold} | " + " | ".join(cells) + " |")
        out_path = paths["results_dir"] / "new_inputs.md"
        out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        print("\n".join(rows))


if __name__ == "__main__":
    main()
