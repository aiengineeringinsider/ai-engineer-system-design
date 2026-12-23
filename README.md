# The AI Engineer's System Design Interview Guide 2027: Code

<p align="center">
  <a href="https://shop.beacons.ai/aiengineeringinsider/7d1386b2-288f-42a2-814e-1c980f3c67de"><img src="assets/cover.jpg" alt="Cover of The AI Engineer's System Design Interview Guide 2027, with a Komodo dragon" width="360"></a>
</p>

<p align="center">
  <a href="https://shop.beacons.ai/aiengineeringinsider/7d1386b2-288f-42a2-814e-1c980f3c67de"><b>Get the book</b></a>
  &nbsp;|&nbsp;
  <a href="https://drive.google.com/file/d/1tx8O8NKpxYqe-SgrmfDA7yZcgqwbhIAR/view?usp=sharing"><b>Read the preview (PDF, 10 pages)</b></a>
</p>

This repository contains the code for the book *The AI Engineer's System Design Interview Guide 2027* by
[AI Engineering Insider](https://aiengineeringinsider.com/). You can run it on a laptop.
You do not need an API key, a GPU, or a model download.

| Folder | Contents | Book chapter |
|---|---|---|
| `lab01_...` to `lab10_...` | Ten labs with exercises and an interview question | 2 to 14 |
| [`papers/`](papers/) | 14 projects, one for each research paper | 13 |
| [`concepts/`](concepts/) | 32 system design concepts, one small file for each | 36 |
| [`book_code/`](book_code/) | The code listings from the chapters | 1, 6, 7, 9 to 12 |

## Quick start

You need Python 3.10 or later.

```bash
git clone https://github.com/aiengineeringinsider/ai-engineer-system-design.git
cd ai-engineer-system-design
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m lab01_chunking.lab
```

You see how the chunk size changes the retrieval result:

```text
 size  overlap  chunks  recall@1
    3        0      89      0.58
    5        1      64      0.75
   10        2      38      0.83
   20        4      18      1.00
   40        8      10      1.00
```

**No time to install?** The `concepts` folder uses only the standard library. Run `python3 concepts/c10_balancing.py`.

## Where to start

The code follows the roadmap of the book.

| Stage | Chapters | Code |
|---|---|---|
| 1. Foundations | 1 to 3 | `book_code/`, lab 10 |
| 2. LLMs and Gen AI | 4 | `papers/p01_attention.py`, lab 8 |
| 3. RAG Systems | 5 | Labs 1, 2, 3, 5, 6 |
| 4. AI Frameworks | 6 | Lab 7 |
| 5. Backend and Cloud | 7 and 8 | Labs 3 and 8 |
| 6. Advanced AI | 9 and 10 | Labs 4 and 9 |
| 7. Evaluation and MLOps | 11 and 12 | Lab 4, `book_code/` |
| 8. Research Papers | 13 | `papers/` |
| Interview Ready | 14 to 37 | `concepts/`, lab 10 |

## Labs

Labs 1 to 7 are about RAG and agents and use LangChain and LangGraph. Labs 8 to 10 use NumPy only.
Each lab has one file, `lab.py`, and a `README.md` with the output, exercises, and an interview question.

| Lab | Subject | Chapter | Goal |
|---|---|---|---|
| [1](lab01_chunking/) | Chunks and similarity | 5 | Divide text into chunks. Then measure how the chunk size changes the retrieval result. |
| [2](lab02_hybrid_search/) | Hybrid search | 5 | Join BM25 and vector search with Reciprocal Rank Fusion (RRF). |
| [3](lab03_rag_service/) | RAG service | 5 | Build a service with a semantic cache, a refusal rule, and a fallback. |
| [4](lab04_evaluation/) | Evaluation | 9 and 11 | Measure retrieval and generation separately. Then use the result to block a bad release. |
| [5](lab05_ann_index/) | Vector index | 5 | Build an inverted file (IVF) index. Then find the balance between recall and cost. |
| [6](lab06_ingestion_security/) | Ingestion and security | 5 | Build idempotent ingestion with access control, PII removal, and an audit log. |
| [7](lab07_agent_loop/) | Agent loop | 6 | Build an agent that always stops and cannot write data without approval. |
| [8](lab08_llm_serving/) | LLM serving | 8 and 12 | Calculate KV-cache memory. Then compare static and continuous batching. |
| [9](lab09_lora/) | LoRA | 9 | Train a LoRA adapter with NumPy only. |
| [10](lab10_recommender/) | Recommender | 2 and 14 | Build a recommender with candidate generation, ranking, and a diversity rule. |

### How to use a lab

1. Read the chapter.
2. Run the lab and compare your output with the output in its README.
3. Do the exercises. Run the tests after each change.
4. Answer the interview question aloud. Use the numbers from the lab.

## Commands

| Task | Command |
|---|---|
| Run one lab | `python -m lab05_ann_index.lab` |
| Run all labs | `python run_all.py` |
| Run all concept samples | `cd concepts && python run_all.py` |
| Check the book listings | `cd book_code && python check.py` |
| Test the labs, listings, and concepts | `python -m pytest tests concepts` |

The paper projects use PyTorch and have their own requirements. See [`papers/README.md`](papers/README.md).

## Use a real model

The labs use small replacements for large models. LSA replaces neural embeddings, and a small scripted chat model
replaces the LLM. The replacements use the LangChain interfaces, so you can put a real model in their place:

```python
from langchain.chat_models import init_chat_model
llm = init_chat_model("openai:<model name>")
```

See `common/models.py`. The design patterns are the same as in production. The numbers are not.

## Problems and solutions

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'common'` | Go to the top folder of the repository. Use `python -m lab01_chunking.lab`, not `python lab.py`. |
| `ModuleNotFoundError: No module named 'langchain'` | Activate the virtual environment, then install `requirements.txt`. |
| `No module named 'torch'` | Install `papers/requirements.txt`. |
| Your times are different from the book | This is normal. Times change from one computer to the next. |

If you find an error, [open an issue](https://github.com/aiengineeringinsider/ai-engineer-system-design/issues). Give the file name, the command, and the full error message.

## The book and more

- Get the book: [The AI Engineer's System Design Interview Guide 2027](https://shop.beacons.ai/aiengineeringinsider/7d1386b2-288f-42a2-814e-1c980f3c67de)
- Preview: [10 pages, PDF](https://drive.google.com/file/d/1tx8O8NKpxYqe-SgrmfDA7yZcgqwbhIAR/view?usp=sharing)
- All guides: [beacons.ai/aiengineeringinsider](https://beacons.ai/aiengineeringinsider)
- Newsletter: [aiengineeringinsider.substack.com](https://aiengineeringinsider.substack.com/subscribe)
- Website: [aiengineeringinsider.com](https://aiengineeringinsider.com/)
# ai-engineer-system-design
