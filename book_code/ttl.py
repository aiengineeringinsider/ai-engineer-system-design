import time
from collections import OrderedDict

class TTLCache:
    def __init__(self, size: int, ttl: float, clock=time.monotonic):
        self.size, self.ttl, self.clock = size, ttl, clock
        self.items: OrderedDict = OrderedDict()

    def get(self, key):
        if key not in self.items:
            return None
        value, expires = self.items[key]
        if self.clock() >= expires:
            del self.items[key]
            return None
        self.items.move_to_end(key)               # most recently used
        return value

    def put(self, key, value):
        self.items[key] = (value, self.clock() + self.ttl)
        self.items.move_to_end(key)
        if len(self.items) > self.size:
            self.items.popitem(last=False)        # remove the oldest
