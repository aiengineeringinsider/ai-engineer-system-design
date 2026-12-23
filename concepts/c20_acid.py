"""Concept 20: take the credits and create the job, or do neither."""
import sqlite3


def start_job(db, team, cost, crash=False):
    with db:                                              # commit at the end, or roll back
        changed = db.execute("UPDATE credits SET balance = balance - ? WHERE team = ? AND balance >= ?",
                             (cost, team, cost)).rowcount
        if changed == 0:
            raise ValueError("not sufficient credits")
        if crash:
            raise RuntimeError("the server stopped")      # between the two changes
        db.execute("INSERT INTO jobs(team, cost) VALUES (?, ?)", (team, cost))


def main():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE credits(team TEXT PRIMARY KEY, balance INT CHECK (balance >= 0))")
    db.execute("CREATE TABLE jobs(id INTEGER PRIMARY KEY, team TEXT, cost INT)")
    db.execute("INSERT INTO credits VALUES ('search', 100)"); db.commit()
    state = lambda: (db.execute("SELECT balance FROM credits").fetchone()[0],
                     db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
    for args in ((60, True), (60, False), (60, False)):
        try:
            start_job(db, "search", *args); result = "ok"
        except (ValueError, RuntimeError) as e:
            result = str(e)
        print(f"{result:26} balance and jobs: {state()}")
    assert state() == (40, 1)


if __name__ == "__main__":
    main()
