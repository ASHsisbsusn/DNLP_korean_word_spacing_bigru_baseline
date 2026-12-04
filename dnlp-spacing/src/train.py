import argparse
import json

from . import metrics
from .baselines import BigramBaseline, MajorityBaseline
from .common import get_paths, load_config, read_texts, set_seed, text_to_chars_labels
from .models import ckpt_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", required=True, choices=["A0", "A", "B", "C"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    paths = get_paths(cfg)
    train, valid = read_texts(paths, "train"), read_texts(paths, "valid")

    if args.model in ("A0", "A"):
        tr = [text_to_chars_labels(t) for t in train]
        chars, labels = [c for c, _ in tr], [y for _, y in tr]
        if args.model == "A0":
            model = MajorityBaseline().fit(labels)
        else:
            model = BigramBaseline(cfg["vocab"]["normalize_digits"],
                                   cfg["baseline"]["bigram_min_count"]).fit(chars, labels)
        model.save(ckpt_path(paths, args.model))
        va = [text_to_chars_labels(t) for t in valid]
        pred = model.predict_chars([c for c, _ in va])
        m = metrics.evaluate([y for _, y in va], pred)
        print(f"[{args.model}] valid macro-F1={m['macro_f1']:.4f} acc={m['accuracy']:.4f}")
        (paths["results_dir"] / f"history_{args.model}.json").write_text(
            json.dumps({"valid": m}, indent=2), encoding="utf-8")
    else:
        from .neural import train_neural
        from .vocab import Vocab
        train_neural(args.model, cfg, paths, Vocab.load(paths["vocab"]), train, valid)


if __name__ == "__main__":
    main()
