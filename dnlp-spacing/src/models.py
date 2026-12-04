from .baselines import BigramBaseline, MajorityBaseline

DESCRIPTIONS = {
    "A0": "다수 클래스 (항상 붙임)",
    "A": "문자 bigram 통계 (백오프)",
    "B": "문자 BiGRU (양방향)",
    "C": "B에서 양방향→단방향 (한 요인 변경)",
}


def ckpt_path(paths, name):
    return paths["ckpt_dir"] / (f"{name}.json" if name in ("A0", "A") else f"{name}.pt")


def load_predictor(name, paths):
    p = ckpt_path(paths, name)
    if not p.exists():
        raise FileNotFoundError(f"{p} 없음 — 먼저 `python -m src.train --model {name}` 실행")
    if name == "A0":
        return MajorityBaseline.load(p)
    if name == "A":
        return BigramBaseline.load(p)
    from .neural import NeuralPredictor  # PyTorch 는 필요할 때만 import
    return NeuralPredictor.load(p, paths["vocab"])
