"""Concept 28: a trace, a log line, and a metric with the same ID."""
import json
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager

SPANS, METRICS = [], defaultdict(list)


@contextmanager
def span(trace_id, name, **data):
    start = time.perf_counter()
    try:
        yield data                                       # the step can add its own data
    finally:
        ms = round((time.perf_counter() - start) * 1000, 1)
        SPANS.append({"trace": trace_id, "span": name, "ms": ms, **data})
        METRICS[f"{name}_ms"].append(ms)                 # only numbers, for alerts


def answer(question):
    trace_id = uuid.uuid4().hex[:8]
    with span(trace_id, "retrieve") as s:
        time.sleep(0.01); s["documents"] = 5
    with span(trace_id, "generate", model="small") as s:
        time.sleep(0.03); s["output_tokens"] = 120
    print(json.dumps({"level": "info", "trace": trace_id, "event": "answered", "length": len(question)}))
    return trace_id


def main():
    t = answer("What is the refund policy?")
    for s in SPANS:
        print(s)
    assert {s["trace"] for s in SPANS} == {t} and METRICS["generate_ms"][0] >= 30


if __name__ == "__main__":
    main()
