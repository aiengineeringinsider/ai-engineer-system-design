# Lab 2: Hybrid search

**Book chapter:** 5, RAG Systems

**Tools:** LangChain retrievers and `EnsembleRetriever`

**Goal:** Join BM25 and vector search with Reciprocal Rank Fusion (RRF).

## Run

From the top folder of the repository:

```bash
python -m lab02_hybrid_search.lab
```

The lab takes a few seconds on a laptop.

## Output

```text
BM25    MRR = 1.000
hybrid  MRR = 1.000
dense   MRR = 0.958

What does E4012 mean?
  BM25    ['e4012']
  hybrid  ['e4012', 'e5003', 'refund']
  dense   ['e4012', 'e5003', 'refund']
```

## What to look for

- BM25 finds the exact error code. The vector search gives a lower MRR on this data.
- RRF uses positions. Thus, you do not have to compare BM25 scores with cosine scores.

## Exercises

1. Change the RRF constant from 60 to 1. Explain the difference.
2. Add three questions that use synonyms. Which method fails?
3. Add a re-ranker that scores the top 10 results again.

## Interview question

Why is BM25 + vector better than vector alone? Give your answer in two minutes. Use the numbers from this lab.

---

[Previous lab](../lab01_chunking/) | [All labs](../README.md#labs) | [Next lab](../lab03_rag_service/)
