import math
from collections import Counter

class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / len(docs)
        self.k1, self.b, n = k1, b, len(docs)
        df = Counter(t for d in self.tf for t in d)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: list[str], i: int) -> float:
        norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
        return sum(self.idf.get(t, 0.0) * self.tf[i][t] * (self.k1 + 1)
                   / (self.tf[i][t] + norm) for t in query)
