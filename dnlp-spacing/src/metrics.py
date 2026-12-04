def _f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def from_counts(tp, fp, fn, tn):
    total = tp + fp + fn + tn
    p1, r1, f1 = _f1(tp, fp, fn)
    _, _, f0 = _f1(tn, fn, fp)  # 클래스 0 관점에서 TP=tn, FP=fn, FN=fp
    return {"accuracy": (tp + tn) / total if total else 0.0,
            "macro_f1": (f0 + f1) / 2,
            "space_precision": p1, "space_recall": r1, "space_f1": f1,
            "confusion": {"TN": tn, "FP": fp, "FN": fn, "TP": tp}}


def evaluate(gold_seqs, pred_seqs):
    tp = fp = fn = tn = 0
    exact = 0
    for g, p in zip(gold_seqs, pred_seqs):
        assert len(g) == len(p), "gold/pred 길이 불일치"
        g, p = g[:-1], p[:-1]  # 마지막 글자 제외
        ok = True
        for a, b in zip(g, p):
            if a == 1 and b == 1: tp += 1
            elif a == 0 and b == 1: fp += 1; ok = False
            elif a == 1 and b == 0: fn += 1; ok = False
            else: tn += 1
        exact += ok
    m = from_counts(tp, fp, fn, tn)
    m["exact_match"] = exact / len(gold_seqs) if gold_seqs else 0.0
    m["n_sentences"] = len(gold_seqs)
    m["n_boundaries"] = tp + fp + fn + tn
    return m
