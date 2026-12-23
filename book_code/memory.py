from datetime import datetime, timezone
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()               # use a database store in production

def remember(user: str, key: str, fact: str, source: str) -> None:
    store.put(("users", user, "facts"), key, {
        "fact": fact, "source": source,
        "saved_at": datetime.now(timezone.utc).isoformat()})

def recall(user: str) -> list[str]:
    return [m.value["fact"] for m in store.search(("users", user, "facts"))]

def forget(user: str, key: str) -> None:
    store.delete(("users", user, "facts"), key)

remember("u1", "language", "Prefers answers in Spanish", "said on 2026-11-02")
remember("u1", "language", "Prefers answers in English", "said on 2026-12-01")
