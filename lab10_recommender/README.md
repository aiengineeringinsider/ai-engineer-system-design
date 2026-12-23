# Lab 10: Recommender

**Book chapter:** 2, Machine Learning, and 14, Video Recommendation System

**Tools:** NumPy

**Goal:** Build a recommender with candidate generation, ranking, and a diversity rule.

## Run

From the top folder of the repository:

```bash
python -m lab10_recommender.lab
```

The lab takes a few seconds on a laptop.

## Output

```text
 candidates  ranker calls  part of the best value
         10         0.2%                   74.4%
         50         1.0%                   94.4%
        300         6.0%                   99.0%
       1000        20.0%                   99.9%
       5000       100.0%                  100.0%

creators in one slate (maximum 2 items each): [7, 0, 46, 36, 1, 32, 34, 34, 29, 38]
```

## What to look for

- The ranker reads only 6% of the items, but the slate has almost the best possible value.
- The first stage sets the limit. The ranker cannot recover an item that is not in the candidates.
- The diversity rule permits a maximum of two items from each creator.

## Exercises

1. Increase the noise in `fast`. How many candidates are necessary now?
2. Add a second candidate source, such as popular items.
3. Measure the value that the diversity rule costs.

## Interview question

How would you design a video recommendation system? Give your answer in two minutes. Use the numbers from this lab.

---

[Previous lab](../lab09_lora/) | [All labs](../README.md#labs)
