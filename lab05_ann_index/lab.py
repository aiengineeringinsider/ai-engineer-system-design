"""Lab 5: build an IVF index as a LangChain vector store, then find the recall and cost curve."""
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore


def make_data(n: int = 20000, dim: int = 32, clusters: int = 100, seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(clusters, dim))
    x = centers[rng.integers(0, clusters, n)] + 1.1 * rng.normal(size=(n, dim))
    q = centers[rng.integers(0, clusters, 100)] + 1.1 * rng.normal(size=(100, dim))
    unit = lambda v: (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)
    return unit(x), unit(q)


class IVF:
    """Inverted file index. K-means divides the vectors; a query reads only `nprobe` lists."""

    def __init__(self, x: np.ndarray, nlist: int = 100, iters: int = 8, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.x, self.c = x, x[rng.choice(len(x), nlist, replace=False)].copy()
        for _ in range(iters):
            near = np.argmax(x @ self.c.T, axis=1)
            for j in range(nlist):
                members = x[near == j]
                if len(members):
                    m = members.mean(0)
                    self.c[j] = m / np.linalg.norm(m)
        near = np.argmax(x @ self.c.T, axis=1)
        self.lists = [np.flatnonzero(near == j) for j in range(nlist)]

    def search(self, q: np.ndarray, k: int, nprobe: int) -> tuple[np.ndarray, int]:
        """Return the ids of the best k vectors and the number of vectors that were read."""
        probe = np.argsort(-(self.c @ q))[:nprobe]
        ids = np.concatenate([self.lists[j] for j in probe])
        return ids[np.argsort(-(self.x[ids] @ q))[:k]], len(ids)


class IVFVectorStore(VectorStore):
    """The IVF index with the LangChain interface, so that a chain or an agent can use it."""

    def __init__(self, documents: list[Document], embedding: Embeddings, nlist: int = 4, nprobe: int = 2):
        self.documents, self.embedding, self.nprobe = documents, embedding, nprobe
        x = np.array(embedding.embed_documents([d.page_content for d in documents]), dtype=np.float32)
        self.index = IVF(x, nlist)

    @classmethod
    def from_texts(cls, texts, embedding, metadatas=None, **kwargs):
        metadatas = metadatas or [{} for _ in texts]
        return cls([Document(page_content=t, metadata=m) for t, m in zip(texts, metadatas)], embedding, **kwargs)

    def similarity_search(self, query: str, k: int = 4, **kwargs) -> list[Document]:
        q = np.array(self.embedding.embed_query(query), dtype=np.float32)
        ids, _ = self.index.search(q, k, kwargs.get("nprobe", self.nprobe))
        return [self.documents[i] for i in ids]


def curve(k: int = 10, probes=(1, 2, 4, 8, 16, 100)) -> list[tuple[int, float, float]]:
    x, queries = make_data()
    index = IVF(x)
    exact = [set(np.argsort(-(x @ q))[:k]) for q in queries]
    rows = []
    for p in probes:
        res = [index.search(q, k, p) for q in queries]
        recall = np.mean([len(set(ids) & e) / k for (ids, _), e in zip(res, exact)])
        rows.append((p, float(recall), float(np.mean([n for _, n in res]) / len(x))))
    return rows


def main() -> None:
    print(f"{'nprobe':>7} {'recall@10':>10} {'vectors read':>13}")
    for p, r, part in curve():
        print(f"{p:>7} {r:>10.3f} {part:>12.1%}")

    from common.corpus import DOCS
    from common.retrieval import LsaEmbeddings
    store = IVFVectorStore.from_texts(list(DOCS.values()), LsaEmbeddings(list(DOCS.values())))
    print("\nas a LangChain retriever:", store.as_retriever(search_kwargs={"k": 1})
          .invoke("How long does express delivery take?")[0].page_content)


if __name__ == "__main__":
    main()
