# Lab 1: Chunks and similarity

**Book chapter:** 5, RAG Systems

**Tools:** LangChain text splitters and vector store

**Goal:** Divide text into chunks. Then measure how the chunk size changes the retrieval result.

## Run

From the top folder of the repository:

```bash
python -m lab01_chunking.lab
```

The lab takes a few seconds on a laptop.

## Output

```text
cosine = 0.9600, dot product after L2 normalization = 0.9600

 size  overlap  chunks  recall@1
    3        0      89      0.58
    5        1      64      0.75
   10        2      38      0.83
   20        4      18      1.00
   40        8      10      1.00
```

## What to look for

- With very small chunks, recall decreases, because one chunk does not contain the full fact.
- After L2 normalization, the dot product and the cosine similarity are equal.

## Exercises

1. Divide the text at sentence ends, not at a word count. Compare the recall.
2. Add parent-child chunks: search the small chunk and return the full document.
3. Find the smallest index that keeps a recall of 1.0.

## Interview question

What happens if the chunk size is too large or too small? Give your answer in two minutes. Use the numbers from this lab.

---

[All labs](../README.md#labs) | [Next lab](../lab02_hybrid_search/)
