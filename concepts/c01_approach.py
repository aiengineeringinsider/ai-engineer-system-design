"""Concept 1: check that a design brief is complete before you draw a box."""
from dataclasses import dataclass, fields


@dataclass
class Brief:
    user_and_goal: str = ""
    not_included: str = ""
    requests_per_second: float = 0
    latency_target: str = ""
    cost_of_a_wrong_answer: str = ""
    main_flow: str = ""
    deep_dive: str = ""
    failure_and_fallback: str = ""
    metric_of_success: str = ""

    def missing(self):
        return [f.name for f in fields(self) if not getattr(self, f.name)]


def main():
    b = Brief(user_and_goal="Support agents find a policy in 5 seconds", requests_per_second=30,
              latency_target="first token in 1 s at P95",
              main_flow="question, search, re-rank, answer with sources")
    print("ask or decide next:", b.missing())
    assert len(b.missing()) == 5


if __name__ == "__main__":
    main()
