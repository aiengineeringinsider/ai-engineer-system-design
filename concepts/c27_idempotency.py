"""Concept 27: a repeated request does not do the work again."""
import hashlib
import json
import sqlite3


class Once:
    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE done(key TEXT PRIMARY KEY, body TEXT, result TEXT)")

    def run(self, key, body, action):
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        with self.db:
            new = self.db.execute("INSERT OR IGNORE INTO done VALUES (?, ?, NULL)", (key, digest)).rowcount
            if not new:
                old, result = self.db.execute("SELECT body, result FROM done WHERE key = ?", (key,)).fetchone()
                if old != digest:
                    raise ValueError("same key, different request")
                return json.loads(result)                     # the saved result
            result = action(body)                             # an error removes the key again
            self.db.execute("UPDATE done SET result = ? WHERE key = ?", (json.dumps(result), key))
            return result


def main():
    sent, once = [], Once()
    def refund(body):
        sent.append(body); return {"refund": len(sent)}
    a = once.run("order-7-refund", {"amount": 20}, refund)
    b = once.run("order-7-refund", {"amount": 20}, refund)    # the agent tries again
    print(a, b, "refunds sent:", len(sent))
    assert a == b and len(sent) == 1


if __name__ == "__main__":
    main()
