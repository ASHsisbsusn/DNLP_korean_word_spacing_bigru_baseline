import argparse
import json
import random
import urllib.request
from pathlib import Path

from .common import (clean_text, get_paths, load_config, set_seed, strip_spaces,
                     text_to_chars_labels, write_jsonl)

NSMC_URL = "https://raw.githubusercontent.com/e9t/nsmc/master/{}"


# ------------------------------------------------------------ 원본 로더
def _download(url, dest):
    dest = Path(dest)
    if not dest.exists():
        print(f"[download] {url}")
        urllib.request.urlretrieve(url, dest)
    return dest


def load_nsmc(raw_dir, parts):
    out = {}
    for part in parts:
        f = _download(NSMC_URL.format(f"ratings_{part}.txt"),
                      Path(raw_dir) / f"nsmc_ratings_{part}.txt")
        with open(f, encoding="utf-8") as fh:
            next(fh)  # 헤더
            texts = []
            for line in fh:
                p = line.rstrip("\n").split("\t")
                texts.append(p[1] if len(p) >= 2 else "")
        out[part] = texts
    return out


def _hf_parquet_urls(config, split):
    """HF Hub 의 parquet 목록 API (표준 라이브러리 urllib 만 사용)."""
    api = f"https://huggingface.co/api/datasets/klue/klue/parquet/{config}/{split}"
    with urllib.request.urlopen(api, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def _load_ynat_via_urllib(raw_dir):
    """datasets/httpx 를 거치지 않는 대체 경로: parquet 을 urllib 로 직접 받아 pandas 로 읽는다."""
    import pandas as pd
    out = {}
    for split, key in (("train", "train"), ("validation", "test")):  # 공식 validation → 우리의 test
        titles = []
        for i, url in enumerate(_hf_parquet_urls("ynat", split)):
            f = _download(url, Path(raw_dir) / f"klue_ynat_{split}_{i}.parquet")
            titles += pd.read_parquet(f)["title"].tolist()
        out[key] = titles
    return out


def load_klue_ynat(raw_dir):
    try:
        from datasets import load_dataset  # pip install datasets
        ds = load_dataset("klue/klue", "ynat")
        return {"train": [r["title"] for r in ds["train"]],
                "test": [r["title"] for r in ds["validation"]]}  # 공식 validation → 우리의 test
    except Exception as e:  # 라이브러리 버전 충돌 등
        print(f"[warn] datasets 로딩 실패({type(e).__name__}: {str(e)[:80]}) → urllib 대체 경로 사용")
        return _load_ynat_via_urllib(raw_dir)


def load_source(name, raw_dir):
    if name == "klue_ynat":
        return load_klue_ynat(raw_dir)
    if name == "nsmc":
        return load_nsmc(raw_dir, ("train", "test"))
    raise ValueError(f"unknown source: {name}")


# ------------------------------------------------------------ 정제
def keep(t, dcfg):
    n_chars = len(strip_spaces(t))
    n_words = len(t.split(" "))
    return dcfg["min_chars"] <= n_chars <= dcfg["max_chars"] and n_words >= dcfg["min_words"]


def prepare(raw, dcfg):
    """원문 리스트 → ({공백제거 키: 문장}, 단계별 제거 통계)."""
    st = {"raw": len(raw)}
    cleaned = [clean_text(t) for t in raw]
    nonempty = [t for t in cleaned if t]
    st["empty_removed"] = len(raw) - len(nonempty)
    kept = [t for t in nonempty if keep(t, dcfg)]
    st["length_or_word_filtered"] = len(nonempty) - len(kept)
    uniq = {}
    for t in kept:
        uniq.setdefault(strip_spaces(t), t)  # 공백만 다른 변형·중복은 첫 문장만 유지
    st["duplicate_removed"] = len(kept) - len(uniq)
    st["kept"] = len(uniq)
    return uniq, st


def describe(texts):
    n_chars = n_bound = n_space = 0
    for t in texts:
        chars, labels = text_to_chars_labels(t)
        n_chars += len(chars)
        n_bound += max(len(chars) - 1, 0)
        n_space += sum(labels[:-1])
    return {"sentences": len(texts),
            "avg_chars": round(n_chars / max(len(texts), 1), 2),
            "space_rate": round(n_space / max(n_bound, 1), 4)}


def write_stats_md(stats, path):
    steps = ["raw", "empty_removed", "length_or_word_filtered", "duplicate_removed", "kept"]
    lines = [f"# 데이터 준비 기록\n\n- 출처(source): `{stats['source']}`",
             f"- seed: {stats['seed']}",
             "- test = 공식 평가 분할, train/valid = 공식 train 을 무작위 분할\n",
             "## 정제 단계별 개수\n",
             "| 단계 | 공식 train | 공식 평가(test) |", "|---|---|---|"]
    for s in steps:
        lines.append(f"| {s} | {stats['train_pool'][s]} | {stats['test'][s]} |")
    lines.append(f"| train에서 test와 겹쳐 제거 | {stats['overlap_with_test_removed']} | - |")
    lines += ["", "## 최종 분할\n", "| 분할 | 문장 수 | 평균 글자 수 | 공백 비율(경계 중 공백) |", "|---|---|---|---|"]
    for k, v in stats["final"].items():
        lines.append(f"| {k} | {v['sentences']} | {v['avg_chars']} | {v['space_rate']} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    paths = get_paths(cfg)
    dcfg = cfg["data"]
    rng = random.Random(cfg["seed"])

    raw = load_source(dcfg["source"], paths["raw"])
    train_pool, st_train = prepare(raw["train"], dcfg)
    test_map, st_test = prepare(raw["test"], dcfg)

    # test 와 겹치는 문장은 train 쪽에서 제거 (누수 방지)
    overlap = [k for k in train_pool if k in test_map]
    for k in overlap:
        del train_pool[k]

    keys = sorted(train_pool)          # 정렬 후 seed 셔플 → 재현 가능
    rng.shuffle(keys)
    if dcfg.get("max_train_samples"):
        keys = keys[: dcfg["max_train_samples"]]
    n_valid = int(round(len(keys) * dcfg["valid_ratio"]))
    valid_keys, train_keys = keys[:n_valid], keys[n_valid:]

    splits = {"train": [train_pool[k] for k in train_keys],
              "valid": [train_pool[k] for k in valid_keys],
              "test": list(test_map.values())}

    # 다른 문체 일반화 평가 세트 (구어체). 어떤 분할과도 겹치지 않게 한다.
    ocfg = cfg.get("ood", {})
    if ocfg.get("enabled"):
        ood_raw = load_nsmc(paths["raw"], ("test",))["test"]
        ood_map, _ = prepare(ood_raw, dcfg)
        seen = set(train_keys) | set(valid_keys) | set(test_map)
        cand = sorted(k for k in ood_map if k not in seen)
        rng.shuffle(cand)
        splits["ood"] = [ood_map[k] for k in cand[: ocfg["n_samples"]]]

    for name, texts in splits.items():
        write_jsonl(paths["processed"] / f"{name}.jsonl", [{"text": t} for t in texts])

    stats = {"source": dcfg["source"], "seed": cfg["seed"],
             "train_pool": st_train, "test": st_test,
             "overlap_with_test_removed": len(overlap),
             "final": {k: describe(v) for k, v in splits.items()}}
    (paths["processed"] / "data_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    write_stats_md(stats, paths["results_dir"] / "data_stats.md")
    print(json.dumps(stats["final"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
