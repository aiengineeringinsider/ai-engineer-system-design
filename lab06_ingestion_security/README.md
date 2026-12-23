# Lab 6: Ingestion and security

**Book chapter:** 5, RAG Systems

**Tools:** LangChain indexing API and a custom retriever

**Goal:** Build idempotent ingestion with access control, PII removal, and an audit log.

## Run

From the top folder of the repository:

```bash
python -m lab06_ingestion_security.lab
```

The lab takes a few seconds on a laptop.

## Output

```text
first load:     {'num_added': 1}
same document:  {'num_skipped': 1}
new roles:      {'num_added': 1, 'num_deleted': 1}
staff finds:    ['faq']
hr finds:       ['pay', 'faq']
stored text:    Salary bands for engineers. Contact [EMAIL]
audit:          {'user': 'cy', 'query': 'salary', 'returned': ['pay', 'faq']}
```

## What to look for

- LangChain skips the second load, because the content hash is the same.
- After a change of roles, the index deletes the old version and adds the new one.
- The staff user cannot find the HR document. The filter operates before the search.
- The audit log records the user, the query, and the returned documents.

## Exercises

1. Add the name of the embedding model to the hash. Why is this necessary?
2. Change the roles of a document. Make sure that the next search uses the new roles.
3. Add a phone-number pattern to the PII rules.

## Interview question

How do you prevent data leakage across users? Give your answer in two minutes. Use the numbers from this lab.

---

[Previous lab](../lab05_ann_index/) | [All labs](../README.md#labs) | [Next lab](../lab07_agent_loop/)
