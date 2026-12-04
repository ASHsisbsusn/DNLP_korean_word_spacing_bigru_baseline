import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .common import (PAD, PAD_ID, UNK, UNK_ID, get_paths, load_config, normalize_chars,
                     read_texts, set_seed, text_to_chars_labels)


class Vocab:
    def __init__(self, token2id, normalize_digits, meta=None):
        self.token2id = token2id
        self.normalize_digits = normalize_digits
        self.meta = meta or {}

    def __len__(self):
        return len(self.token2id)

    def encode(self, chars):
        chars = normalize_chars(chars, self.normalize_digits)
        return [self.token2id.get(c, UNK_ID) for c in chars]

    def is_unk(self, ch):
        ch = normalize_chars([ch], self.normalize_digits)[0]
        return ch not in self.token2id

    def save(self, path):
        obj = {"config": {"tokenization": "character(syllable), spaces removed",
                          "normalize_digits": self.normalize_digits, **self.meta},
               "special_tokens": {PAD: PAD_ID, UNK: UNK_ID},
               "token2id": self.token2id}
        Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path):
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(obj["token2id"], obj["config"]["normalize_digits"], obj["config"])


def build_vocab(train_texts, min_freq, normalize_digits):
    cnt = Counter()
    for t in train_texts:
        chars, _ = text_to_chars_labels(t)
        cnt.update(normalize_chars(chars, normalize_digits))
    token2id = {PAD: PAD_ID, UNK: UNK_ID}
    for ch, f in sorted(cnt.items(), key=lambda x: (-x[1], x[0])):  # 결정적 순서
        if f >= min_freq:
            token2id[ch] = len(token2id)
    n_tok = sum(cnt.values())
    kept_tok = sum(f for ch, f in cnt.items() if f >= min_freq)
    meta = {"min_freq": min_freq, "vocab_size": len(token2id),
            "train_char_types": len(cnt), "train_char_tokens": n_tok,
            "train_token_coverage": round(kept_tok / n_tok, 6)}
    return Vocab(token2id, normalize_digits, meta)


def oov_stats(vocab, texts):
    tok = unk_tok = 0
    types, unk_types = set(), set()
    for t in texts:
        chars, _ = text_to_chars_labels(t)
        for c, i in zip(normalize_chars(chars, vocab.normalize_digits), vocab.encode(chars)):
            tok += 1
            types.add(c)
            if i == UNK_ID:
                unk_tok += 1
                unk_types.add(c)
    return {"tokens": tok, "unk_tokens": unk_tok,
            "oov_token_rate": round(unk_tok / max(tok, 1), 6),
            "types": len(types), "unk_types": len(unk_types),
            "oov_type_rate": round(len(unk_types) / max(len(types), 1), 6)}


def examples(vocab, texts, seed, k=3):
    """문장 → 토큰 → ID 예시 k개 (마지막 1개는 가능하면 UNK 포함 문장)."""
    rng = random.Random(seed)
    pick = rng.sample(texts, min(k - 1, len(texts)))
    unk_sents = [t for t in texts if any(vocab.is_unk(c) for c in text_to_chars_labels(t)[0])]
    if unk_sents:
        pick.append(rng.choice(unk_sents))
    return pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    paths = get_paths(cfg)

    train = read_texts(paths, "train")
    vocab = build_vocab(train, cfg["vocab"]["min_freq"], cfg["vocab"]["normalize_digits"])
    vocab.save(paths["vocab"])

    report = {"vocab": vocab.meta, "oov_valid": oov_stats(vocab, read_texts(paths, "valid"))}
    for extra in ("test", "ood"):
        if (paths["processed"] / f"{extra}.jsonl").exists():
            report[f"oov_{extra}"] = oov_stats(vocab, read_texts(paths, extra))

    lines = ["# 어휘 구축 보고\n",
             f"- 토큰화: 글자(음절) 단위, 공백 제거 / 숫자 정규화: {vocab.normalize_digits}",
             f"- 최소 빈도: {vocab.meta['min_freq']} (미만은 `<UNK>`), 특수 토큰: `<PAD>`=0, `<UNK>`=1",
             f"- 어휘 크기: **{vocab.meta['vocab_size']}** (train 글자 종류 {vocab.meta['train_char_types']}개 중)",
             f"- train 토큰 커버리지: {vocab.meta['train_token_coverage']}\n",
             "## 미등록어(OOV) 비율 — 어휘는 train 에서만 만들었음\n",
             "| 평가 세트 | 토큰 수 | UNK 토큰 | **OOV 토큰 비율** | 글자 종류 | UNK 종류 | OOV 종류 비율 |",
             "|---|---|---|---|---|---|---|"]
    for k, s in report.items():
        if k.startswith("oov_"):
            lines.append(f"| {k[4:]} | {s['tokens']} | {s['unk_tokens']} | **{s['oov_token_rate']}** | "
                         f"{s['types']} | {s['unk_types']} | {s['oov_type_rate']} |")
    lines.append("\n## 문장 → 토큰 → ID 예시 (valid)\n")
    for i, t in enumerate(examples(vocab, read_texts(paths, "valid"), cfg["seed"]), 1):
        chars, _ = text_to_chars_labels(t)
        ids = vocab.encode(chars)
        n = 12
        lines += [f"**예시 {i}**", f"- 문장: `{t}`",
                  f"- 입력 토큰(공백 제거): `{chars[:n]}{' …' if len(chars) > n else ''}`",
                  f"- ID: `{ids[:n]}{' …' if len(ids) > n else ''}`\n"]
    (paths["results_dir"] / "vocab_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (paths["results_dir"] / "vocab_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
