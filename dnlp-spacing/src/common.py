import json
import random
import re
import unicodedata
from pathlib import Path

import yaml

PAD, UNK = "<PAD>", "<UNK>"
PAD_ID, UNK_ID = 0, 1
IGNORE = -100  # 손실/평가에서 제외할 위치(패딩, 문장 마지막 글자)


# ---------------------------------------------------------------- 설정/seed
def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_paths(cfg):
    p = {k: Path(v) for k, v in cfg["paths"].items()}
    p["raw"] = p["data_dir"] / "raw"
    p["processed"] = p["data_dir"] / "processed"
    for k in ("results_dir", "ckpt_dir", "raw", "processed"):
        p[k].mkdir(parents=True, exist_ok=True)
    p["vocab"].parent.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_texts(paths, split):
    return [r["text"] for r in read_jsonl(paths["processed"] / f"{split}.jsonl")]


# ---------------------------------------------------------------- 텍스트
def clean_text(t):
    """NFC 정규화 + 연속 공백(탭·개행 포함)을 한 칸으로 + 양끝 공백 제거."""
    t = unicodedata.normalize("NFC", t or "")
    return re.sub(r"\s+", " ", t).strip()


def strip_spaces(t):
    return t.replace(" ", "")


def to_chars(text):
    """정제 후 공백을 제거한 글자 리스트 (모델 입력)."""
    return list(strip_spaces(clean_text(text)))


def text_to_chars_labels(text):
    """공백이 있는 정제된 문장 → (글자 리스트, 라벨 리스트). 라벨[i]=1 이면 i번째 글자 뒤에 공백."""
    chars, labels = [], []
    for ch in text:
        if ch == " ":
            if labels:
                labels[-1] = 1
        else:
            chars.append(ch)
            labels.append(0)
    if labels:
        labels[-1] = 0
    return chars, labels


def restore(chars, labels):
    """글자 + 라벨 → 띄어쓰기가 복원된 문자열."""
    out = []
    for i, c in enumerate(chars):
        out.append(c)
        if i < len(chars) - 1 and labels[i] == 1:
            out.append(" ")
    return "".join(out)


def normalize_chars(chars, normalize_digits):
    """직접 구현 추가 기능: 모든 숫자 글자를 '0'으로 통일(글자 수·라벨 위치는 그대로)."""
    if not normalize_digits:
        return chars
    return ["0" if c.isdigit() else c for c in chars]
