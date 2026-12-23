"""LangChain parts that the RAG labs share: documents, embeddings, and retrievers."""
import re

import numpy as np
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore
from rank_bm25 import BM25Okapi

STOP = set("a an and are at can do does for from have how i in is it many much my of on or "
           "the this to we what when why with you".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def to_documents(docs: dict[str, str]) -> list[Document]:
    return [Document(id=k, page_content=v, metadata={"id": k}) for k, v in docs.items()]


class LsaEmbeddings(Embeddings):
    """A local embedding model from TF-IDF and SVD. No API key and no download are necessary.

    To use a real model, replace this class with, for example, OpenAIEmbeddings().
    """

    def __init__(self, texts: list[str], dim: int = 8):
        words = sorted({w for t in texts for w in tokenize(t)})
        self.vocab = {w: i for i, w in enumerate(words)}
        tf = np.array([self._count(t) for t in texts])
        self.idf = np.log(1 + len(texts) / (tf > 0).sum(0))
        _, _, vt = np.linalg.svd(tf * self.idf, full_matrices=False)
        self.proj = vt[:dim].T

    def _count(self, text: str) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for w in tokenize(text):
            if w in self.vocab:
                v[self.vocab[w]] += 1
        return v

    def embed_query(self, text: str) -> list[float]:
        v = (self._count(text) * self.idf) @ self.proj
        n = np.linalg.norm(v)
        return (v / n if n > 1e-9 else np.zeros(len(v))).tolist()      # zero: no known words

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # A text with no known word gets a very small vector, because cosine similarity cannot use zero.
        vectors = [self.embed_query(t) for t in texts]
        return [v if any(v) else [1e-6] * len(v) for v in vectors]


def vector_store(documents: list[Document], dim: int = 8) -> InMemoryVectorStore:
    embeddings = LsaEmbeddings([d.page_content for d in documents], dim)
    return InMemoryVectorStore.from_documents(documents, embeddings)


class Bm25Retriever(BaseRetriever):
    """Sparse search with the LangChain retriever interface. It finds exact words, such as error codes."""

    documents: list[Document]
    k: int = 5

    def model_post_init(self, context) -> None:
        self._index = BM25Okapi([tokenize(d.page_content) for d in self.documents])

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        scores = self._index.get_scores(tokenize(query))
        return [self.documents[i] for i in np.argsort(-scores)[:self.k] if scores[i] > 0]


def bm25(documents: list[Document], k: int = 5) -> Bm25Retriever:
    return Bm25Retriever(documents=documents, k=k)


def hybrid(documents: list[Document], k: int = 5) -> EnsembleRetriever:
    """EnsembleRetriever joins the two lists with Reciprocal Rank Fusion (RRF)."""
    dense = vector_store(documents).as_retriever(search_kwargs={"k": k})
    return EnsembleRetriever(retrievers=[bm25(documents, k), dense], weights=[0.5, 0.5], c=60, id_key="id")
