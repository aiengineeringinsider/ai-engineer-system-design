"""Concept 2: how many model servers do you need?"""
import math


def replicas(requests_per_s, seconds_per_answer, streams_per_gpu, spare=0.3, minimum=2):
    in_progress = requests_per_s * seconds_per_answer        # Little's law
    needed = in_progress / (streams_per_gpu * (1 - spare))   # keep some capacity free
    return max(minimum, math.ceil(needed))                   # two or more, so one can fail


def main():
    for rate in (1, 20, 100):
        small, large = replicas(rate, 8, 32), replicas(rate, 8, 96)
        print(f"{rate:4} requests/s: {small:3} small GPUs or {large:3} large GPUs")
    assert replicas(20, 8, 32) == 8 and replicas(1, 8, 32) == 2


if __name__ == "__main__":
    main()
