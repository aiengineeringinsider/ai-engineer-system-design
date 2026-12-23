import time

class TokenBucket:
    """Permit `rate` units each second, with bursts of up to `capacity`."""
    def __init__(self, rate: float, capacity: float, clock=time.monotonic):
        self.rate, self.capacity, self.clock = rate, capacity, clock
        self.level, self.last = capacity, clock()

    def allow(self, cost: float = 1.0) -> bool:
        now = self.clock()
        self.level = min(self.capacity, self.level + (now - self.last) * self.rate)
        self.last = now
        if self.level < cost:
            return False
        self.level -= cost
        return True
