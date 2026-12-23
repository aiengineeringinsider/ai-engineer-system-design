"""Lab 4: measure LangChain retrievers and answers separately, then stop a bad release."""
import math
import re

import numpy as np

from common.corpus import DOCS, GOLDEN
from common.retrieval import to_documents, tokenize, vector_store


def recall_at_k(found: list[str], relevant: set[str], k: int) -> float:
    return len(set(found[:k]) & relevant) / len(relevant)


def ndcg_at_k(found: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(found[:k]) if d in relevant)
    best = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / best


def faithfulness(answer: str, context: str, threshold: float = 0.8) -> float:
    """Part of the claims that the context supports.

    A production system uses an NLI model or an LLM judge. This lab uses word overlap,
    and a number in a claim must also be in the context.
    """
    ctx = set(tokenize(context))
    claims = [c for c in re.split(r"(?<=[.!?])\s+", answer) if tokenize(c)]
    if not claims:
        return 0.0
    ok = 0
    for c in claims:
        words = tokenize(c)
        numbers = [w for w in words if w.isdigit()]
        overlap = sum(w in ctx for w in words) / len(words)
        ok += overlap >= threshold and all(n in ctx for n in numbers)
    return ok / len(claims)


def bootstrap_ci(a: list[float], b: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% confidence interval for mean(b) - mean(a), with the same questions in a and b."""
    d = np.array(b) - np.array(a)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    def run(dim):
        retriever = vector_store(to_documents(DOCS), dim).as_retriever(search_kwargs={"k": 5})
        return [[d.metadata["id"] for d in found] for found in retriever.batch([q for q, _ in GOLDEN])]
    old, new = run(8), run(2)
    scores = []
    for name, res in [("release A (8 dimensions)", old), ("release B (2 dimensions)", new)]:
        r = np.mean([recall_at_k(f, rel, 3) for f, (_, rel) in zip(res, GOLDEN)])
        scores.append([ndcg_at_k(f, rel, 3) for f, (_, rel) in zip(res, GOLDEN)])
        print(f"{name}: Recall@3 = {r:.2f}, nDCG@3 = {np.mean(scores[-1]):.2f}")
    lo, hi = bootstrap_ci(*scores)
    print(f"B - A in nDCG@3: 95% interval [{lo:.2f}, {hi:.2f}]")
    print("release gate for B:", "BLOCK, B is worse than A" if hi < 0 else "PASS")
    ctx = DOCS["refund"]
    print("faithful answer:  ", faithfulness("A customer can request a refund within 30 days.", ctx))
    print("incorrect number: ", faithfulness("A customer can request a refund within 60 days.", ctx))


if __name__ == "__main__":
    main()
