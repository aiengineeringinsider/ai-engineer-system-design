# Lab 4: Evaluation

**Book chapter:** 9, Advanced AI, and 11, AI Evaluation and Observability

**Tools:** LangChain retrievers

**Goal:** Measure retrieval and generation separately. Then use the result to block a bad release.

## Run

From the top folder of the repository:

```bash
python -m lab04_evaluation.lab
```

The lab takes a few seconds on a laptop.

## Output

```text
release A (8 dimensions): Recall@3 = 1.00, nDCG@3 = 0.97
release B (2 dimensions): Recall@3 = 0.92, nDCG@3 = 0.78
B - A in nDCG@3: 95% interval [-0.37, -0.04]
release gate for B: BLOCK, B is worse than A
faithful answer:   1.0
incorrect number:  0.0
```

## What to look for

- Release B has a Recall@3 above 0.9, but its rank quality is lower. One metric is not sufficient.
- The full confidence interval is below zero. Thus, the decrease is not only noise.
- The faithfulness check finds an incorrect number.

## Exercises

1. Write an answer that is false but passes the word-overlap check. Why is an NLI model better?
2. Add MRR and Precision@K.
3. Use only 4 questions. What happens to the interval?

## Interview question

How do you evaluate retrieval vs generation separately? Give your answer in two minutes. Use the numbers from this lab.

---

[Previous lab](../lab03_rag_service/) | [All labs](../README.md#labs) | [Next lab](../lab05_ann_index/)
