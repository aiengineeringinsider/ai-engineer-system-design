"""Concept 6: two copies of a value, and a broken network between them."""


class Copy:
    def __init__(self):
        self.value, self.other, self.connected = "v1", None, True


def write(node, value, prefer):
    if node.connected:
        node.value = node.other.value = value
        return "ok"
    if prefer == "consistency":
        return "refused"                    # no answer is better than two different values
    node.value = value                      # prefer availability: accept it, correct it later
    return "ok, but the copies differ"


def main():
    for prefer in ("consistency", "availability"):
        a, b = Copy(), Copy()
        a.other, b.other = b, a
        a.connected = b.connected = False   # the network between the copies stops
        result = write(a, "v2", prefer)
        print(f"{prefer:13} write: {result:26} read from A: {a.value}, from B: {b.value}")
        assert (a.value == b.value) == (prefer == "consistency")


if __name__ == "__main__":
    main()
