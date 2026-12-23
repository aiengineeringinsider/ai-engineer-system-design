"""Lab 6: idempotent ingestion, access control, PII removal, and an audit log with LangChain."""
import re
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.indexing import InMemoryRecordManager, index
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore

from common.corpus import DOCS
from common.retrieval import LsaEmbeddings

PII = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
       (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[CARD]")]
VOCABULARY = list(DOCS.values()) + ["salary bands engineers payment last day month contact"]


def scrub(text: str) -> str:
    for pattern, tag in PII:
        text = pattern.sub(tag, text)
    return text


class SecureRetriever(BaseRetriever):
    """Apply the access filter BEFORE the search. A filter after the search can leak data."""

    store: InMemoryVectorStore
    tenant: str
    roles: set[str]
    k: int = 3

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun):
        def allowed(d: Document) -> bool:
            return d.metadata["tenant"] == self.tenant and bool(self.roles & set(d.metadata["roles"]))
        found = self.store.similarity_search_with_score(query, k=self.k, filter=allowed)
        return [d for d, score in found if score > 0.1]


class AuditLog(BaseCallbackHandler):
    """A LangChain callback records each retrieval. The retriever code does not change."""

    raise_error = True          # if the audit fails, the request fails

    def __init__(self, user: str, log: list[dict]):
        self.user, self.log = user, log

    def on_retriever_start(self, serialized: Any, query: str, **kwargs) -> None:
        self.query = scrub(query)

    def on_retriever_end(self, documents, **kwargs) -> None:
        self.log.append({"user": self.user, "query": self.query,
                         "returned": [d.metadata["source"] for d in documents]})


class KnowledgeBase:
    def __init__(self):
        self.store = InMemoryVectorStore(LsaEmbeddings(VOCABULARY, dim=11))
        self.records = InMemoryRecordManager(namespace="lab06")
        self.records.create_schema()
        self.audit: list[dict] = []

    def upsert(self, source: str, tenant: str, roles: set[str], text: str) -> dict:
        """`index` compares a hash of the content and the metadata. It writes only the changes."""
        doc = Document(page_content=scrub(" ".join(text.split())),
                       metadata={"source": source, "tenant": tenant, "roles": sorted(roles)})
        r = index([doc], self.records, self.store, cleanup="incremental",
                  source_id_key="source", key_encoder="sha256")
        return {k: v for k, v in r.items() if v}

    def search(self, user: str, tenant: str, roles: set[str], query: str) -> list[str]:
        retriever = SecureRetriever(store=self.store, tenant=tenant, roles=roles)
        found = retriever.invoke(query, config={"callbacks": [AuditLog(user, self.audit)]})
        return [d.metadata["source"] for d in found]


def main() -> None:
    kb = KnowledgeBase()
    print("first load:    ", kb.upsert("pay", "acme", {"hr"}, "Salary bands for engineers. Contact ana@acme.com."))
    print("same document: ", kb.upsert("pay", "acme", {"hr"}, "Salary bands for  engineers. Contact ana@acme.com."))
    print("new roles:     ", kb.upsert("pay", "acme", {"hr", "cfo"}, "Salary bands for engineers. Contact ana@acme.com."))
    kb.upsert("faq", "acme", {"hr", "staff"}, "Salary payment is on the last day of the month.")
    kb.upsert("pay2", "globex", {"hr"}, "Salary bands for engineers.")
    print("staff finds:   ", kb.search("bo", "acme", {"staff"}, "salary"))
    print("hr finds:      ", kb.search("cy", "acme", {"hr"}, "salary"))
    print("stored text:   ", [d["text"] for d in kb.store.store.values()][0])
    print("audit:         ", kb.audit[-1])


if __name__ == "__main__":
    main()
