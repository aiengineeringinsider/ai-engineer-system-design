import numpy as np
import pytest

from common.corpus import DOCS, GOLDEN
from common.models import FunctionChatModel
from common.retrieval import bm25, hybrid, to_documents
from lab01_chunking.lab import recall_at_1, split
from lab02_hybrid_search.lab import mrr
from lab03_rag_service.lab import RagService
from lab04_evaluation.lab import faithfulness, ndcg_at_k, recall_at_k
from lab05_ann_index.lab import IVFVectorStore, curve
from lab06_ingestion_security.lab import KnowledgeBase
from lab07_agent_loop.lab import OUTBOX, run
from lab08_llm_serving.lab import cost_per_million, kv_cache_gb, simulate
from lab09_lora.lab import experiment
from lab10_recommender.lab import Recommender


def test_01_chunks_obey_the_size_and_keep_metadata():
    chunks = split(to_documents(DOCS), 10, 2)
    assert max(len(c.page_content.split()) for c in chunks) <= 10
    assert {c.metadata["id"] for c in chunks} == set(DOCS)
    assert recall_at_1(3, 0)[0] < recall_at_1(20, 4)[0]


def test_02_hybrid_finds_exact_codes():
    docs = to_documents(DOCS)
    assert hybrid(docs).invoke("What does E4012 mean?")[0].metadata["id"] == "e4012"
    assert mrr(hybrid(docs)) >= 0.9 and mrr(bm25(docs)) >= 0.9


def test_03_cache_refusal_fallback_and_isolation():
    s = RagService(DOCS)
    q = "How long does express delivery take?"
    assert s.ask(q)["status"] == "ok" and s.ask(q)["status"] == "cache"
    assert s.ask(q, tenant="other")["status"] == "ok"
    s.index_version += 1
    assert s.ask(q)["status"] == "ok"
    assert s.ask("Who won the football game?")["status"] == "refused"

    def broken(messages):
        raise TimeoutError
    b = RagService(DOCS, llm=FunctionChatModel(reply=broken))
    assert b.ask(q)["status"] == "degraded" and b.ask(q)["status"] == "degraded"


def test_04_metrics():
    assert recall_at_k(["x", "a"], {"a", "b"}, 2) == 0.5
    assert ndcg_at_k(["a"], {"a"}, 3) == 1.0 and ndcg_at_k(["x", "a"], {"a"}, 3) < 1
    assert faithfulness("A customer can request a refund within 30 days.", DOCS["refund"]) == 1
    assert faithfulness("A customer can request a refund within 60 days.", DOCS["refund"]) == 0


def test_05_recall_increases_with_nprobe():
    rows = curve(probes=(1, 8, 100))
    recall = [r for _, r, _ in rows]
    assert recall == sorted(recall) and recall[-1] == pytest.approx(1)
    assert recall[0] < 0.85 and recall[1] > 0.9 and rows[1][2] < 0.2


def test_05_ivf_is_a_langchain_retriever():
    from common.retrieval import LsaEmbeddings
    texts = list(DOCS.values())
    r = IVFVectorStore.from_texts(texts, LsaEmbeddings(texts), nprobe=4).as_retriever(search_kwargs={"k": 1})
    assert r.invoke("How long does express delivery take?")[0].page_content == DOCS["shipping"]


def test_06_idempotent_and_isolated():
    kb, text = KnowledgeBase(), "Salary a@b.com 4111 1111 1111 1111"
    assert kb.upsert("d", "t1", {"hr"}, text) == {"num_added": 1}
    assert kb.upsert("d", "t1", {"hr"}, text) == {"num_skipped": 1}
    assert kb.upsert("d", "t1", {"hr", "x"}, text) == {"num_added": 1, "num_deleted": 1}
    stored = [d["text"] for d in kb.store.store.values()]
    assert len(stored) == 1 and "@" not in stored[0] and "4111" not in stored[0]
    assert kb.search("u", "t2", {"hr"}, "salary") == [] and kb.search("u", "t1", {"y"}, "salary") == []
    assert kb.search("u", "t1", {"hr"}, "salary") == ["d"] and len(kb.audit) == 3


def test_07_agent_always_stops_and_does_not_write_without_approval():
    once = lambda name, args: lambda n: (name, args) if n == 0 else None
    assert run(once("calculator", {"expression": "25*12"})) == "Answer: 300"
    assert "repeated" in run(lambda n: ("calculator", {"expression": "1+1"}))
    assert "step limit" in run(lambda n: ("calculator", {"expression": f"{n}+1"}))
    assert "not permitted" in run(once("calculator", {"expression": "__import__('os')"}))
    mail = once("send_email", {"body": "hello"})
    assert run(mail).startswith("PAUSED") and "DENIED" in run(mail, approval="no") and OUTBOX == []
    assert run(mail, approval="yes") == "Answer: sent" and OUTBOX == ["hello"]


def test_08_serving():
    assert kv_cache_gb(32, 8, 128, 8192) == pytest.approx(1.0737, abs=1e-3)
    assert cost_per_million(3.6, 1000) == pytest.approx(1.0)
    lengths = [1, 10] * 20
    static, cont = simulate(lengths, 4, False), simulate(lengths, 4, True)
    assert static[0] == 100 and cont[0] < static[0] and cont[1] <= 1


def test_09_lora_learns_only_with_sufficient_rank():
    low, w, first, bad = experiment(1)
    good, _, _, last = experiment(4)
    assert last < first / 100 and bad > last * 10
    x = np.ones((1, 64))
    assert np.allclose(good(x), x @ good.merge())
    assert good.trainable == 512


def test_10_recommender_obeys_the_creator_limit():
    r = Recommender()
    user = np.random.default_rng(2).normal(size=16)
    slate = r.recommend(user)
    assert len(slate) == len(set(slate.tolist())) == 10
    assert np.bincount(r.creator[slate]).max() <= 2


def test_golden_set_uses_known_documents():
    assert all(rel <= set(DOCS) for _, rel in GOLDEN)
