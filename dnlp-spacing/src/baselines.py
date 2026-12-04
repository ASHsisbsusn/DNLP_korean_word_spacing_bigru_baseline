import json
from pathlib import Path

from .common import normalize_chars


class MajorityBaseline:
    name = "A0"

    def __init__(self, majority=0):
        self.majority = majority

    def fit(self, label_seqs):
        n = [0, 0]
        for y in label_seqs:
            for v in y[:-1]:
                n[v] += 1
        self.majority = 1 if n[1] > n[0] else 0
        return self

    def predict_chars(self, seqs):
        return [([self.majority] * (len(s) - 1) + [0]) if s else [] for s in seqs]

    def save(self, path):
        Path(path).write_text(json.dumps({"type": "majority", "majority": self.majority}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["majority"])


class BigramBaseline:
    name = "A"

    def __init__(self, normalize_digits=True, min_count=1):
        self.normalize_digits = normalize_digits
        self.min_count = min_count
        self.uni, self.bi, self.majority = {}, {}, 0

    def fit(self, char_seqs, label_seqs):
        n = [0, 0]
        for chars, y in zip(char_seqs, label_seqs):
            s = normalize_chars(chars, self.normalize_digits)
            for i in range(len(s) - 1):
                v = y[i]
                n[v] += 1
                self.uni.setdefault(s[i], [0, 0])[v] += 1
                self.bi.setdefault(s[i] + s[i + 1], [0, 0])[v] += 1
        self.majority = 1 if n[1] > n[0] else 0
        return self

    def _p_space(self, s, i):
        st = self.bi.get(s[i] + s[i + 1])
        if st and sum(st) >= self.min_count:
            return st[1] / sum(st)
        st = self.uni.get(s[i])           # 백오프 1: 왼쪽 글자 단독 통계
        if st:
            return st[1] / sum(st)
        return float(self.majority)       # 백오프 2: 다수 클래스

    def predict_chars(self, seqs):
        out = []
        for s in seqs:
            if not s:
                out.append([])
                continue
            s = normalize_chars(s, self.normalize_digits)
            out.append([1 if self._p_space(s, i) > 0.5 else 0 for i in range(len(s) - 1)] + [0])
        return out

    def save(self, path):
        Path(path).write_text(json.dumps(
            {"type": "bigram", "normalize_digits": self.normalize_digits, "min_count": self.min_count,
             "majority": self.majority, "uni": self.uni, "bi": self.bi}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        o = json.loads(Path(path).read_text(encoding="utf-8"))
        m = cls(o["normalize_digits"], o["min_count"])
        m.uni, m.bi, m.majority = o["uni"], o["bi"], o["majority"]
        return m
