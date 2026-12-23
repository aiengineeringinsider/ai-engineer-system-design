"""Measure recall, latency, memory, and build time of FAISS indexes.

The data is synthetic: clustered vectors with a low internal dimension, which is
closer to real embeddings than random noise. Your own data will give other numbers.
Run:  python index_benchmark.py
"""
import time
import faiss
import numpy as np

N, D, Q, K = 200_000, 256, 1_000, 10
rng = np.random.default_rng(0)
basis = rng.normal(size=(48, D))
centers = rng.normal(size=(2_000, 48))


def sample(n):
    z = centers[rng.integers(0, len(centers), n)] + 0.6 * rng.normal(size=(n, 48))
    x = (z @ basis + 0.5 * rng.normal(size=(n, D))).astype("float32")
    faiss.normalize_L2(x)
    return x


def search(index, queries, rerank=None, encode=lambda q: q):
    """One query at a time on one thread. With rerank: more candidates, then exact scores."""
    faiss.omp_set_num_threads(1)
    start, found = time.perf_counter(), []
    for q in queries:
        ids = index.search(encode(q[None]), rerank or K)[1][0]
        if rerank:
            ids = ids[ids >= 0]
            ids = ids[np.argsort(-(data[ids] @ q))[:K]]
        found.append(ids)
    ms = (time.perf_counter() - start) * 1000 / len(queries)
    faiss.omp_set_num_threads(4)
    return found, ms


def build(spec):
    start = time.perf_counter()
    index = faiss.index_factory(D, spec, faiss.METRIC_INNER_PRODUCT)
    index.train(data[:100_000])
    index.add(data)
    return index, time.perf_counter() - start


def show(name, index, seconds, rerank=None, encode=lambda q: q, mb=None):
    found, ms = search(index, queries, rerank, encode)
    recall = np.mean([len(set(a) & set(b)) / K for a, b in zip(found, truth)])
    mb = mb or len(faiss.serialize_index(index)) / 1e6
    print(f"{name:26}{recall:10.3f}{ms:8.2f}{mb:8.0f}{seconds:9.1f}", flush=True)


if __name__ == "__main__":
    data, queries = sample(N), sample(Q)
    exact, s = build("Flat")
    truth = exact.search(queries, K)[1]
    print(f"{'index':26}{'recall@10':>10}{'ms':>8}{'MB':>8}{'build s':>9}")
    show("Flat", exact, s)
    ivf, s = build("IVF1024,Flat")
    for p in (4, 16, 64):
        ivf.nprobe = p
        show(f"IVF nprobe={p}", ivf, s)
    hnsw, s = build("HNSW16,Flat")
    for ef in (16, 64, 256):
        hnsw.hnsw.efSearch = ef
        show(f"HNSW16 ef_search={ef}", hnsw, s)
    pq, s = build("IVF1024,PQ64")
    pq.nprobe = 16
    show("IVF-PQ, 64 bytes", pq, s)
    show("IVF-PQ, exact top 100", pq, s, rerank=100)
    sq, s = build("SQ8")
    show("SQ8", sq, s)
    pack = lambda x: np.packbits(x > 0, axis=1)
    start = time.perf_counter()
    binary = faiss.IndexBinaryFlat(D)
    binary.add(pack(data))
    s, mb = time.perf_counter() - start, N * D / 8 / 1e6
    show("Binary", binary, s, encode=pack, mb=mb)
    show("Binary, exact top 100", binary, s, rerank=100, encode=pack, mb=mb)
