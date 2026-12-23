"""Lab 8: KV-cache memory, continuous batching, and cost for each token."""
import random


def kv_cache_gb(layers: int, kv_heads: int, head_dim: int, tokens: int, batch: int = 1,
                bytes_per_value: int = 2) -> float:
    """2 (key and value) x layers x heads x head size x tokens x batch x bytes, in GB (10^9 bytes)."""
    return 2 * layers * kv_heads * head_dim * tokens * batch * bytes_per_value / 1e9


def cost_per_million(gpu_dollars_per_hour: float, tokens_per_second: float) -> float:
    return gpu_dollars_per_hour / (tokens_per_second * 3600) * 1e6


def simulate(lengths: list[int], slots: int, continuous: bool) -> tuple[int, float]:
    """One step makes one token for each active request. Return (steps, slot utilization).

    Static batching: a new batch starts only when all requests in the old batch finish.
    Continuous batching: a new request fills a slot immediately.
    """
    queue, active, steps = list(lengths), [], 0
    while queue or active:
        if continuous or not active:
            while queue and len(active) < slots:
                active.append(queue.pop(0))
        active = [n - 1 for n in active if n > 1]
        steps += 1
    return steps, sum(lengths) / (steps * slots)


def main() -> None:
    # A model with the shape of Llama 3 8B: 32 layers, 8 KV heads, head size 128.
    one = kv_cache_gb(32, 8, 128, 8192)
    print(f"KV cache for one request of 8192 tokens: {one:.2f} GB")
    print(f"KV cache for 32 requests:                {one * 32:.1f} GB\n")
    rng = random.Random(0)
    lengths = [rng.choice([20, 40, 80, 400]) for _ in range(200)]
    for name, mode in [("static", False), ("continuous", True)]:
        steps, use = simulate(lengths, 16, mode)
        # Example values: 50 steps each second, GPU at 2.50 dollars each hour.
        tps = sum(lengths) / (steps / 50)
        print(f"{name:<11} steps = {steps:>5}  utilization = {use:.0%}  "
              f"tokens/s = {tps:.0f}  cost = ${cost_per_million(2.5, tps):.2f} per 1M tokens")


if __name__ == "__main__":
    main()
