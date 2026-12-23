"""Lab 1: divide text into chunks with LangChain and measure the effect on retrieval."""
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.corpus import DOCS, GOLDEN
from common.retrieval import to_documents, vector_store


def split(documents: list[Document], size: int, overlap: int) -> list[Document]:
    """Divide the documents. The size is in words, and each chunk keeps the metadata of its document."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=[". ", " "],
        length_function=lambda t: len(t.split()))
    return splitter.split_documents(documents)


def recall_at_1(size: int, overlap: int) -> tuple[float, int]:
    chunks = split(to_documents(DOCS), size, overlap)
    for c in chunks:
        c.id = None                         # many chunks have one parent: let the store make the ids
    store = vector_store(chunks, dim=min(12, len(chunks)))
    hits = [any(store.embeddings.embed_query(q))
            and store.similarity_search(q, k=1)[0].metadata["id"] in rel for q, rel in GOLDEN]
    return float(np.mean(hits)), len(chunks)


def main() -> None:
    a, b = np.array([3.0, 4.0]), np.array([4.0, 3.0])
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    dot = (a / np.linalg.norm(a)) @ (b / np.linalg.norm(b))
    print(f"cosine = {cos:.4f}, dot product after L2 normalization = {dot:.4f}\n")
    print(f"{'size':>5} {'overlap':>8} {'chunks':>7} {'recall@1':>9}")
    for size, overlap in [(3, 0), (5, 1), (10, 2), (20, 4), (40, 8)]:
        r, n = recall_at_1(size, overlap)
        print(f"{size:>5} {overlap:>8} {n:>7} {r:>9.2f}")


if __name__ == "__main__":
    main()
