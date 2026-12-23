"""Concept 7: a user must always see their own last message."""


class Store:
    def __init__(self):
        self.leader, self.follower = [], []

    def write(self, message):
        self.leader.append(message)
        return len(self.leader)                 # the client keeps this version number

    def copy(self):                             # runs a little later
        self.follower = list(self.leader)

    def read(self, need_version=0):
        fresh = len(self.follower) >= need_version
        return ("follower", self.follower) if fresh else ("leader", self.leader)


def main():
    s = Store()
    s.write("Hello"); s.copy()
    version = s.write("Use a shorter answer")   # not copied yet
    print("eventual:         ", *s.read())
    print("read your writes: ", *s.read(version))
    assert "Use a shorter answer" not in s.read()[1] and "Use a shorter answer" in s.read(version)[1]


if __name__ == "__main__":
    main()
