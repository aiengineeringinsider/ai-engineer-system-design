"""Lab 2: join BM25 and vector search with the LangChain EnsembleRetriever."""
from langchain_core.retrievers import BaseRetriever

from common.corpus import DOCS, GOLDEN
from common.retrieval import bm25, hybrid, to_documents, vector_store


def mrr(retriever: BaseRetriever) -> float:
    """Mean reciprocal rank: 1.0 when the correct document is always first."""
    total = 0.0
    for (_, rel), found in zip(GOLDEN, retriever.batch([q for q, _ in GOLDEN])):
        ranks = [i for i, d in enumerate(found, start=1) if d.metadata["id"] in rel]
        total += 1 / ranks[0] if ranks else 0
    return total / len(GOLDEN)


def main() -> None:
    docs = to_documents(DOCS)
    retrievers = {"BM25": bm25(docs), "hybrid": hybrid(docs),
                  "dense": vector_store(docs).as_retriever(search_kwargs={"k": 5})}
    for name, r in retrievers.items():
        print(f"{name:<7} MRR = {mrr(r):.3f}")
    q = "What does E4012 mean?"
    print(f"\n{q}")
    for name, r in retrievers.items():
        print(f"  {name:<7}", [d.metadata["id"] for d in r.invoke(q)][:3])


if __name__ == "__main__":
    main()
