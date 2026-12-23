# Lab 9: LoRA

**Book chapter:** 9, Advanced AI

**Tools:** NumPy

**Goal:** Train a LoRA adapter with NumPy only.

## Run

From the top folder of the repository:

```bash
python -m lab09_lora.lab
```

The lab takes a few seconds on a laptop.

## Output

```text
The new task changes the weights with a matrix of rank 4.

rank  trainable  of full  loss before  loss after
   1        128     3.1%       3.4645    2.004886
   2        256     6.2%       3.4645    1.107537
   4        512    12.5%       3.4645    0.000000
   8       1024    25.0%       3.4645    0.000000
```

## What to look for

- The new task has a rank of 4. With a rank of 1 or 2, the adapter cannot learn all of it.
- A rank of 4 is sufficient, with 12.5% of the parameters.
- `merge()` puts the adapter in the weights. The output does not change.

## Exercises

1. Set `b` to random values at the start. What happens to the first loss?
2. Add noise to `y`. Does a rank of 8 still help?
3. Serve three adapters with one frozen `w`.

## Interview question

When do you choose LoRA vs QLoRA vs full fine-tuning? Give your answer in two minutes. Use the numbers from this lab.

---

[Previous lab](../lab08_llm_serving/) | [All labs](../README.md#labs) | [Next lab](../lab10_recommender/)
