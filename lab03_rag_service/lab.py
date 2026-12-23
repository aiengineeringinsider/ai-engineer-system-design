r"""Lab 3: a RAG service as a LangGraph graph, with a cache, a refusal path, and a fallback.

    START -> cache --hit--> END
                 \--miss--> retrieve --weak evidence--> refuse -> END
                                    \--good evidence--> generate --error--> fallback -> END
"""
import time
from typing import TypedDict

import numpy as np
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from common.corpus import DOCS
from common.models import extractive_model
from common.retrieval import hybrid, to_documents, vector_store

PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context. If the answer is not there, reply NOT IN CONTEXT."),
    ("human", "<context>\n{context}\n</context>\n\nQuestion: {question}")])


class State(TypedDict, total=False):
    question: str
    tenant: str
    documents: list[Document]
    answer: str
    sources: list[str]
    status: str            # "ok", "cache", "refused", or "degraded"


class RagService:
    def __init__(self, docs: dict[str, str], llm: BaseChatModel | None = None,
                 cache_threshold: float = 0.95, min_score: float = 0.35, ttl_s: float = 3600):
        documents = to_documents(docs)
        self.store, self.retriever = vector_store(documents), hybrid(documents)
        self.chain = PROMPT | (llm or extractive_model()) | StrOutputParser()
        self.cache_threshold, self.min_score, self.ttl_s = cache_threshold, min_score, ttl_s
        self.index_version, self._cache = 1, []
        self.graph = self._build()

    # --- nodes -------------------------------------------------------------------------------
    def _check_cache(self, s: State) -> State:
        q = np.array(self.store.embeddings.embed_query(s["question"]))
        for vec, tenant, version, made, answer, sources in self._cache:
            if (tenant == s["tenant"] and version == self.index_version
                    and time.monotonic() - made < self.ttl_s and vec @ q >= self.cache_threshold):
                return {"answer": answer, "sources": sources, "status": "cache"}
        return {}

    def _retrieve(self, s: State) -> State:
        if not any(self.store.embeddings.embed_query(s["question"])):
            return {"documents": []}            # the question has no word from the knowledge base
        best = self.store.similarity_search_with_score(s["question"], k=1)[0][1]
        return {"documents": self.retriever.invoke(s["question"])[:1] if best >= self.min_score else []}

    def _refuse(self, s: State) -> State:
        return {"answer": "I do not have information about this.", "sources": [], "status": "refused"}

    def _generate(self, s: State) -> State:
        context = "\n\n".join(d.page_content for d in s["documents"])
        try:
            answer = self.chain.invoke({"context": context, "question": s["question"]})
        except Exception:                       # the model endpoint failed
            return {"status": "degraded"}
        sources = [d.metadata["id"] for d in s["documents"]]
        vec = np.array(self.store.embeddings.embed_query(s["question"]))
        self._cache.append((vec, s["tenant"], self.index_version, time.monotonic(), answer, sources))
        return {"answer": answer, "sources": sources, "status": "ok"}

    def _fallback(self, s: State) -> State:
        """Show the source text. Do not cache a failure."""
        top = s["documents"][0]
        return {"answer": top.page_content, "sources": [top.metadata["id"]]}

    # --- graph -------------------------------------------------------------------------------
    def _build(self):
        g = StateGraph(State)
        for name, fn in [("cache", self._check_cache), ("retrieve", self._retrieve), ("refuse", self._refuse),
                         ("generate", self._generate), ("fallback", self._fallback)]:
            g.add_node(name, fn)
        g.add_edge(START, "cache")
        g.add_conditional_edges("cache", lambda s: END if s.get("status") == "cache" else "retrieve",
                                ["retrieve", END])
        g.add_conditional_edges("retrieve", lambda s: "generate" if s["documents"] else "refuse",
                                ["generate", "refuse"])
        g.add_conditional_edges("generate", lambda s: "fallback" if s["status"] == "degraded" else END,
                                ["fallback", END])
        g.add_edge("refuse", END)
        g.add_edge("fallback", END)
        return g.compile()

    def ask(self, question: str, tenant: str = "public") -> State:
        return self.graph.invoke({"question": question, "tenant": tenant})


def main() -> None:
    from common.models import FunctionChatModel

    s = RagService(DOCS)
    for q in ["How long does express delivery take?", "How long does the express delivery take?",
              "Who won the football game?"]:
        a = s.ask(q)
        print(f"[{a['status']:<8}] {q}\n    {a['answer']}  {a['sources']}")

    def broken(messages):
        raise TimeoutError("model endpoint does not respond")
    a = RagService(DOCS, llm=FunctionChatModel(reply=broken)).ask("What does E4012 mean?")
    print(f"[{a['status']:<8}] model failure\n    {a['answer']}  {a['sources']}")
    print("\n" + s.graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
