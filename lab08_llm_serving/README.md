# Lab 8: LLM serving

**Book chapter:** 8, Cloud and DevOps, and 12, AI Infrastructure and MLOps

**Tools:** NumPy

**Goal:** Calculate KV-cache memory. Then compare static and continuous batching.

## Run

From the top folder of the repository:

```bash
python -m lab08_llm_serving.lab
```

The lab takes a few seconds on a laptop.

## Output

```text
KV cache for one request of 8192 tokens: 1.07 GB
KV cache for 32 requests:                34.4 GB

static      steps =  5200  utilization = 31%  tokens/s = 248  cost = $2.81 per 1M tokens
continuous  steps =  1780  utilization = 90%  tokens/s = 723  cost = $0.96 per 1M tokens
```

## What to look for

- 32 long requests use more memory for the KV cache than an 8B model uses for its weights in FP16.
- Continuous batching fills empty slots immediately. Thus, the cost for each token decreases.
- The speed and the GPU price are example values. Replace them with your measurements.

## Exercises

1. Give all requests the same length. Why does the advantage disappear?
2. Add a memory limit that sets the number of slots.
3. Calculate the KV cache with 32 KV heads (no grouped-query attention).

## Interview question

How do continuous batching and dynamic batching improve throughput? Give your answer in two minutes. Use the numbers from this lab.

---

[Previous lab](../lab07_agent_loop/) | [All labs](../README.md#labs) | [Next lab](../lab09_lora/)
