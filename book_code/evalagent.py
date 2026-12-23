from collections.abc import Callable
from math import comb

def evaluate(tasks: list[dict], run: Callable, trials: int = 5) -> dict:
    """Each task has an input, a fresh environment, and a check of the final state."""
    passed = []
    for task in tasks:
        wins = 0
        for _ in range(trials):
            env = task["make_env"]()              # a clean state for each trial
            run(task["input"], env)
            wins += bool(task["check"](env))      # look at the state, not the text
        passed.append(wins)
    n = len(tasks)
    return {"pass_rate": sum(passed) / (n * trials),
            # chance that 3 trials out of `trials` all pass, averaged over tasks
            "pass_3_times": sum(comb(w, 3) / comb(trials, 3) for w in passed) / n}
