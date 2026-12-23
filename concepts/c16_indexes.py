"""Concept 16: the same query without an index and with one."""
import sqlite3
import time

QUERY = "SELECT id FROM requests WHERE team = 42 ORDER BY created DESC LIMIT 20"


def measure(db):
    plan = db.execute("EXPLAIN QUERY PLAN " + QUERY).fetchall()[0][3]
    start = time.perf_counter()
    for _ in range(20):
        db.execute(QUERY).fetchall()
    return plan, (time.perf_counter() - start) * 50


def main():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE requests(id INTEGER PRIMARY KEY, team INT, created INT, tokens INT)")
    db.executemany("INSERT INTO requests(team, created, tokens) VALUES (?, ?, ?)",
                   ((i * 7919 % 1000, i, i % 500) for i in range(500_000)))
    before = measure(db)
    db.execute("CREATE INDEX by_team ON requests(team, created)")   # filter first, then sort
    after = measure(db)
    for name, (plan, ms) in (("before", before), ("after", after)):
        print(f"{name:7}{ms:8.3f} ms   {plan}")
    assert after[1] < before[1]


if __name__ == "__main__":
    main()
