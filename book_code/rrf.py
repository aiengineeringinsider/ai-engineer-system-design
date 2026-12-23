from collections import defaultdict

def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    score: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for position, doc_id in enumerate(ranking, start=1):
            score[doc_id] += 1 / (k + position)
    return sorted(score, key=lambda d: -score[d])
