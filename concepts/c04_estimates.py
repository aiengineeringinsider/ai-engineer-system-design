"""Concept 4: a fast estimate for a RAG assistant."""


def estimate(users, questions_per_day, docs, chunks_per_doc=10, dims=768,
             tokens_in=3000, tokens_out=300, price_in=1.0, price_out=4.0):
    per_day = users * questions_per_day
    average = per_day / 86_400                               # seconds in a day
    vectors = docs * chunks_per_doc
    return {
        "average requests/s": round(average, 1),
        "peak requests/s": round(average * 3, 1),            # assume a peak of 3x
        "vector memory GB": round(vectors * dims * 4 / 1e9, 1),   # 4 bytes for each number
        "output tokens/s at peak": round(average * 3 * tokens_out),
        "model cost per day $": round(per_day * (tokens_in * price_in + tokens_out * price_out) / 1e6),
    }


def main():
    r = estimate(users=50_000, questions_per_day=10, docs=1_000_000)
    for k, v in r.items():
        print(f"{k:26}{v:>10,}")
    assert r["vector memory GB"] == 30.7 and r["model cost per day $"] == 2100


if __name__ == "__main__":
    main()
