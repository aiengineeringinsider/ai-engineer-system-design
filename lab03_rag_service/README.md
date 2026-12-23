# Lab 3: RAG service

**Book chapter:** 5, RAG Systems

**Tools:** LangGraph and LangChain

**Goal:** Build a service with a semantic cache, a refusal rule, and a fallback.

## Run

From the top folder of the repository:

```bash
python -m lab03_rag_service.lab
```

The lab takes a few seconds on a laptop.

## Output

```text
[ok      ] How long does express delivery take?
    Standard delivery takes 4 to 6 days. Express delivery takes 1 day. Parcels to islands take 3 more days.  ['shippin...
[cache   ] How long does the express delivery take?
    Standard delivery takes 4 to 6 days. Express delivery takes 1 day. Parcels to islands take 3 more days.  ['shippin...
[refused ] Who won the football game?
    I do not have information about this.  []
[degraded] model failure
    Error E4012. This code appears when the card processor rejects a payment. Ask the customer to use a different card...
```

## What to look for

- The second question has different words, but it uses the cache.
- Each step is a node in the graph: cache, retrieve, refuse, generate, fallback. The lab prints the graph.
- The service refuses a question that has no source.
- If the model fails, the fallback node returns the source text.

## Exercises

1. Decrease `cache_threshold` to 0.6. Find a question that gets an incorrect cached answer.
2. Add a circuit breaker that opens after three failures.
3. Add a rule that does not cache questions with personal data.

## Interview question

How do you cache results effectively? Give your answer in two minutes. Use the numbers from this lab.

---

[Previous lab](../lab02_hybrid_search/) | [All labs](../README.md#labs) | [Next lab](../lab04_evaluation/)
