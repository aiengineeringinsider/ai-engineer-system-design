def monthly_cost(users, requests, tokens_in, tokens_out, price_in, price_out,
                 cached=0.0, cache_discount=0.9, answered_by_cache=0.0):
    """Prices are for 1M tokens. `cached` is the part of the input in the prefix cache."""
    calls = users * requests * (1 - answered_by_cache)
    price = price_in * (1 - cached * cache_discount)
    return calls * (tokens_in * price + tokens_out * price_out) / 1e6

base = monthly_cost(10_000, 60, 3_000, 400, 1.0, 4.0)
better = monthly_cost(10_000, 60, 3_000, 400, 1.0, 4.0, cached=0.5, answered_by_cache=0.2)
