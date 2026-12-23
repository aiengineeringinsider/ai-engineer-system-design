"""Paper 8. RAG: train the query encoder from answers only, with a LangChain vector store."""
import random
import re
import torch
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from shared import seed

DIM, K = 256, 8
WORDS = {}


def bag(text):                                     # a fixed random vector for each word
    v = torch.zeros(DIM)
    for w in re.findall(r"[a-z]+|\d+", text.lower()):
        if w not in WORDS:
            WORDS[w] = torch.randn(DIM) / DIM ** 0.5
        v += WORDS[w]
    return v / v.norm()


class QueryEncoder(Embeddings):
    """Documents keep fixed vectors. Only the query side has a matrix that learns."""
    def __init__(self):
        self.W = torch.eye(DIM, requires_grad=True)

    def encode(self, text):
        v = bag(text) @ self.W
        return v / v.norm()

    def embed_documents(self, texts):
        return [bag(t).tolist() for t in texts]

    def embed_query(self, text):
        return self.encode(text).detach().tolist()


def make_data(rng, items=60):
    docs, questions = [], []
    for name in rng.sample(range(1000, 9999), items):
        price, stock = rng.randint(100, 999), rng.randint(100, 999)
        docs += [f"The price of item {name} is {price} dollars", f"The stock of item {name} is {stock} units"]
        questions.append([(f"how much does item {name} cost", str(price)),
                          (f"how many of item {name} are left", str(stock))])
    return docs, sum(questions[:40], []), sum(questions[40:], [])


def answer_probability(question, answer, encoder, store):
    found = store.similarity_search(question, k=K)
    q = encoder.encode(question)
    scores = torch.stack([q @ bag(d.page_content) for d in found])
    p_doc = (scores * 20).softmax(0)                                   # p(z | x)
    p_ans = torch.tensor([0.95 if answer in d.page_content.split() else 0.001 for d in found])
    return (p_doc * p_ans).sum()                                       # sum over the documents


def hit_rate(questions, store):
    return sum(a in store.similarity_search(q, k=1)[0].page_content.split() for q, a in questions) / len(questions)


def main():
    seed()
    rng = random.Random(0)
    docs, train, test = make_data(rng)
    encoder = QueryEncoder()
    store = InMemoryVectorStore(encoder)
    store.add_texts(docs)
    before = hit_rate(test, store)
    opt = torch.optim.Adam([encoder.W], 3e-3)
    for _ in range(6):
        rng.shuffle(train)
        for i in range(0, len(train), 16):
            loss = -torch.stack([answer_probability(q, a, encoder, store).log() for q, a in train[i:i + 16]]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    after = hit_rate(test, store)
    # Change one fact in the index. The model does not train again.
    question, old = test[0]
    first = store.similarity_search(question, k=1)[0]
    store.delete([first.id])
    store.add_texts([first.page_content.replace(old, "555")])
    updated = store.similarity_search(question, k=1)[0].page_content
    print(f"correct document first, new items: before {before:.2f}, after {after:.2f}")
    print(f"after an index update: {updated}")
    return dict(before=before, after=after, updated="555" in updated)


if __name__ == "__main__":
    main()
