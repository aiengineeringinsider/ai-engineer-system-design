"""Concept 17: copy the log to the followers, then replace a failed leader."""


class Node:
    def __init__(self, name):
        self.name, self.log = name, []


def write(leader, followers, entry, wait_for):
    """wait_for = 0 is asynchronous. wait_for = 1 waits for one follower."""
    leader.log.append(entry)
    for f in followers[:wait_for]:
        f.log = list(leader.log)
    return "confirmed"


def failover(followers):
    return max(followers, key=lambda f: len(f.log))      # the most complete copy


def main():
    for wait_for in (0, 1):
        leader, followers = Node("A"), [Node("B"), Node("C")]
        for f in followers:
            f.log = ["m1"]
        leader.log = ["m1"]
        write(leader, followers, "m2", wait_for)
        new = failover(followers)                        # A stops now
        print(f"wait for {wait_for}: new leader {new.name}, log {new.log}")
        assert ("m2" in new.log) == bool(wait_for)


if __name__ == "__main__":
    main()
