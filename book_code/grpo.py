import re
import numpy as np

def reward(answer: str, truth: str) -> float:
    """One point for the correct result and a small part for the format."""
    found = re.search(r"<answer>(.*?)</answer>", answer, re.S)
    if not found:
        return 0.0
    return 0.1 + 0.9 * (found[1].strip() == truth)

def advantages(rewards: list[float]) -> np.ndarray:
    """GRPO: compare each answer with the other answers to the same prompt."""
    r = np.array(rewards)
    return (r - r.mean()) / (r.std() + 1e-8)

answers = ["<answer>42</answer>", "<answer>41</answer>", "42", "<answer>42</answer>"]
rewards = [reward(a, "42") for a in answers]       # [1.0, 0.1, 0.0, 1.0]
