"""Concept 29: a leader needs the votes of more than half of the nodes."""


class Node:
    def __init__(self, name):
        self.name, self.term, self.voted_for = name, 0, None

    def vote(self, candidate, term):
        if term > self.term:                       # a new election: the old vote ends
            self.term, self.voted_for = term, None
        if term == self.term and self.voted_for in (None, candidate):
            self.voted_for = candidate
            return True
        return False                               # one vote for each term


def elect(candidate, reachable, cluster_size):
    term = candidate.term + 1
    votes = sum(n.vote(candidate.name, term) for n in reachable)
    return votes > cluster_size // 2, votes


def main():
    nodes = [Node(x) for x in "ABCDE"]
    left, right = nodes[:2], nodes[2:]             # the network divides the cluster
    print("A with A, B:    ", elect(nodes[0], left, 5))
    print("C with C, D, E: ", elect(nodes[2], right, 5))
    assert not elect(nodes[0], left, 5)[0]


if __name__ == "__main__":
    main()
