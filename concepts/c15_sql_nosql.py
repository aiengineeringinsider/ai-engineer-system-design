"""Concept 15: money in tables, conversations as documents."""
import json
import sqlite3


def setup():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE teams(id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE usage(team_id INTEGER REFERENCES teams(id), model TEXT, cost REAL);
        CREATE TABLE chats(key TEXT PRIMARY KEY, document TEXT);   -- a simple document store
    """)
    db.executemany("INSERT INTO teams VALUES (?, ?)", [(1, "search"), (2, "support")])
    db.executemany("INSERT INTO usage VALUES (?, ?, ?)", [(1, "large", 9.0), (1, "small", 1.0), (2, "small", 2.5)])
    return db


def cost_by_team(db):                       # a question that nobody planned: SQL is good at this
    return db.execute("""SELECT name, SUM(cost) FROM usage JOIN teams ON teams.id = team_id
                         GROUP BY name ORDER BY 2 DESC""").fetchall()


def save_chat(db, user, chat, messages):    # one key, one document, no fixed columns
    db.execute("INSERT OR REPLACE INTO chats VALUES (?, ?)", (f"{user}/{chat}", json.dumps(messages)))


def main():
    db = setup()
    messages = [{"role": "user", "text": "Hi"}, {"role": "tool", "name": "search", "hits": 3}]
    save_chat(db, "u1", "c9", messages)
    print(cost_by_team(db))
    chat = json.loads(db.execute("SELECT document FROM chats WHERE key = 'u1/c9'").fetchone()[0])
    print("messages in the chat:", len(chat))
    assert cost_by_team(db)[0] == ("search", 10.0)


if __name__ == "__main__":
    main()
