import argparse

from .common import get_paths, load_config, read_texts, strip_spaces


def words(texts):
    return [w for t in texts for w in t.split(" ")]


def bigrams(texts):
    return [s[i:i + 2] for s in map(strip_spaces, texts) for i in range(len(s) - 1)]


def oov_rate(items, known):
    return sum(x not in known for x in items) / max(len(items), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--keywords", nargs="*", default=[])
    args = ap.parse_args()
    paths = get_paths(load_config(args.config))
    train = read_texts(paths, "train")
    tw, tb = set(words(train)), set(bigrams(train))

    splits = [s for s in ("train", "valid", "test", "ood") if (paths["processed"] / f"{s}.jsonl").exists()]
    data = {s: read_texts(paths, s) for s in splits}
    L = ["# 분포 이동 점검 (train 대비)\n",
         "| 분할 | 문장 수 | 어절 OOV 비율 | 글자쌍(bigram) OOV 비율 |", "|---|---|---|---|"]
    for s in splits:
        if s == "train":
            continue
        L.append(f"| {s} | {len(data[s])} | {oov_rate(words(data[s]), tw):.4f} | {oov_rate(bigrams(data[s]), tb):.4f} |")
    L.append("\n※ 어절/글자쌍이 train 에 없을수록 통계·신경망 모델 모두 불리하다. valid 보다 test 가 높으면 분포 이동의 증거.\n")
    if args.keywords:
        L += ["## 키워드 포함 문장 수\n", "| 키워드 | " + " | ".join(splits) + " |", "|---|" + "---|" * len(splits)]
        for kw in args.keywords:
            L.append(f"| `{kw}` | " + " | ".join(str(sum(kw in t for t in data[s])) for s in splits) + " |")
    out = paths["results_dir"] / "shift_check.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
