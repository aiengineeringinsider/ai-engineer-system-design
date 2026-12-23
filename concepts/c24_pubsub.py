"""Concept 24: an event log that many services read at their own speed."""


class EventLog:
    def __init__(self):
        self.events, self.position = [], {}            # each group has its own position

    def publish(self, event):
        self.events.append(event)

    def read(self, group, limit=10):
        start = self.position.get(group, 0)
        return self.events[start:start + limit]

    def commit(self, group, count):                    # after the work is complete
        self.position[group] = self.position.get(group, 0) + count

    def replay(self, group):
        self.position[group] = 0


def main():
    log = EventLog()
    for i in range(3):
        log.publish({"type": "answer.rated", "id": i, "good": i != 1})
    log.commit("billing", len(log.read("billing")))
    batch = log.read("evaluation", limit=1); log.commit("evaluation", len(batch))
    print("billing waits for", len(log.read("billing")), "events, evaluation for", len(log.read("evaluation")))
    log.replay("evaluation")                           # a new metric: read all the events again
    print("after a replay, evaluation reads", len(log.read("evaluation")))
    assert len(log.read("evaluation")) == 3 and not log.read("billing")


if __name__ == "__main__":
    main()
