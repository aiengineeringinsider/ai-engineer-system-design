"""Concept 5: the availability of a chain and of copies."""
from math import prod


def in_series(*parts):                      # all parts must work
    return prod(parts)


def with_copies(part, copies):              # one working copy is sufficient
    return 1 - (1 - part) ** copies


def minutes_down_per_month(availability):
    return (1 - availability) * 30 * 24 * 60


def main():
    gateway, search, model = 0.9999, 0.999, 0.995
    one = in_series(gateway, search, model)
    two = in_series(gateway, search, with_copies(model, 2))
    for name, a in (("one model provider", one), ("two model providers", two)):
        print(f"{name:20} {a:.3%}, {minutes_down_per_month(a):.0f} minutes down each month")
    assert one < 0.995 < two < 0.999


if __name__ == "__main__":
    main()
