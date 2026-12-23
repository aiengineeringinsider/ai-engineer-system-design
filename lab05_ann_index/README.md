# Lab 5: Vector index

**Book chapter:** 5, RAG Systems

**Tools:** a LangChain `VectorStore` class

**Goal:** Build an inverted file (IVF) index. Then find the balance between recall and cost.

## Run

From the top folder of the repository:

```bash
python -m lab05_ann_index.lab
```

The lab takes a few seconds on a laptop.

## Output

```text
 nprobe  recall@10  vectors read
      1      0.781         1.1%
      2      0.871         2.2%
      4      0.921         4.2%
      8      0.948         8.3%
     16      0.980        16.4%
    100      1.000       100.0%
```

## What to look for

- When `nprobe` increases, recall increases and the query reads more vectors.
- You can get most of the recall when you read only a small part of the data.

## Exercises

1. Change `nlist` to 25 and to 400. Compare the curves at the same number of vectors.
2. Store the vectors as int8. Measure the loss of recall.
3. Write the smallest `nprobe` that gives a recall of 0.95.

## Interview question

What are the trade-offs between accuracy and latency in vector search? Give your answer in two minutes. Use the numbers from this lab.

## The benchmark of Chapter 5

`index_benchmark.py` makes the recall and latency numbers of Chapter 5. It uses FAISS:

```bash
pip install faiss-cpu
python lab05_ann_index/index_benchmark.py
```

---

[Previous lab](../lab04_evaluation/) | [All labs](../README.md#labs) | [Next lab](../lab06_ingestion_security/)
