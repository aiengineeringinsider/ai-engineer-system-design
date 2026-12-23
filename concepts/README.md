# 32 System Design Concepts

Samples for Chapter 36 of *The AI Engineer's System Design Interview Guide 2027*. There is one small file for each concept.
You can read a file in about one minute.

The samples use only the standard library. You need Python 3.10 or later, and you do not install anything.

## Run

```bash
cd concepts
python c10_balancing.py      # one sample
python run_all.py            # all of them, in less than one minute
```

To run the tests, install `pytest` and use `python -m pytest` in this folder.

## Foundations

| File | Concept | What the sample shows |
|---|---|---|
| [c01_approach.py](c01_approach.py) | Approach | Which parts of a design brief are missing |
| [c02_scaling.py](c02_scaling.py) | Scaling | The number of GPUs for a load, from Little's law |
| [c03_latency.py](c03_latency.py) | Latency | 1% slow calls become 9.5% slow requests |
| [c04_estimates.py](c04_estimates.py) | Estimates | 31 GB of vectors, but $2,100 each day for the model |
| [c05_nines.py](c05_nines.py) | Availability | 263 minutes down each month with one provider, 49 with two |
| [c06_cap.py](c06_cap.py) | CAP theorem | A store that refuses a write, and one that accepts it |
| [c07_consistency.py](c07_consistency.py) | Consistency | A user who always sees their own change |

## Networking and traffic

| File | Concept | What the sample shows |
|---|---|---|
| [c08_dns.py](c08_dns.py) | DNS | How long a client keeps an old address |
| [c09_cdn.py](c09_cdn.py) | CDNs | The part of the requests that the edge answers |
| [c10_balancing.py](c10_balancing.py) | Load balancing | The P95 wait decreases from 18.8 s to 1.6 s |
| [c11_gateway.py](c11_gateway.py) | API gateway | Keys, team limits, and model rules in one place |
| [c12_http.py](c12_http.py) | HTTP and connections | A new connection for each call against one open connection |
| [c13_api_styles.py](c13_api_styles.py) | REST, RPC, GraphQL | The same data with three API styles |
| [c14_realtime.py](c14_realtime.py) | SSE streaming | A stream that continues after a lost connection |

## Data storage

| File | Concept | What the sample shows |
|---|---|---|
| [c15_sql_nosql.py](c15_sql_nosql.py) | SQL and NoSQL | Usage in SQL tables and conversations as documents |
| [c16_indexes.py](c16_indexes.py) | Indexes | A query before and after an index |
| [c17_replication.py](c17_replication.py) | Replication | A failover that loses a write, and one that does not |
| [c18_sharding.py](c18_sharding.py) | Sharding | One large tenant that needs its own parts |
| [c19_hashing.py](c19_hashing.py) | Consistent hashing | 10% of the keys move with a ring, 91% with modulo |
| [c20_acid.py](c20_acid.py) | ACID transactions | Credits and a job that change together or not at all |

## Caching

| File | Concept | What the sample shows |
|---|---|---|
| [c21_caching.py](c21_caching.py) | Caching | 50 requests together, one model call |
| [c22_eviction.py](c22_eviction.py) | Cache eviction | The hit rate of LRU, LFU, and FIFO on three loads |

## Asynchronous processing

| File | Concept | What the sample shows |
|---|---|---|
| [c23_queues.py](c23_queues.py) | Queues and back pressure | A full queue that refuses work |
| [c24_pubsub.py](c24_pubsub.py) | Event streams | A new reader that replays old events |

## Reliability

| File | Concept | What the sample shows |
|---|---|---|
| [c25_rate_limit.py](c25_rate_limit.py) | Rate limits | A limit for tokens, not only for requests |
| [c26_breaker.py](c26_breaker.py) | Circuit breakers | A breaker that opens and uses the backup model |
| [c27_idempotency.py](c27_idempotency.py) | Idempotency | Two refund calls, one refund |
| [c28_observability.py](c28_observability.py) | Observability | A log line, a metric, and a trace with one ID |

## Distributed coordination

| File | Concept | What the sample shows |
|---|---|---|
| [c29_consensus.py](c29_consensus.py) | Leader election | A group that has the majority, and one that does not |
| [c30_locks.py](c30_locks.py) | Distributed locks | An old worker that the store refuses |
| [c31_discovery.py](c31_discovery.py) | Service discovery | Only servers that are healthy and have the model |

## Architecture

| File | Concept | What the sample shows |
|---|---|---|
| [c32_microservices.py](c32_microservices.py) | Microservices | One interface, first local and then as a service |

## Notes

- c12 and c32 start a small server on your own computer and stop it again.
- The times in c03, c12, c16, and c28 change from one computer to the next.
- The samples explain the ideas. In production, use a tested product such as Redis, Kafka, PostgreSQL, or Envoy.

---

[Back to the main page](../README.md)
