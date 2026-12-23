# 14 Research Paper Projects

Code for Chapter 13 of *The AI Engineer's System Design Interview Guide 2027*. There is one small project for each paper.
Each file runs alone on a CPU and downloads no data.

## Run

```bash
cd papers
pip install -r requirements.txt
python p01_attention.py        # one project
python run_all.py              # all of them, about 6 minutes on two cores
python -m pytest test_papers.py
```

## Projects

| File | Paper | What you see |
|---|---|---|
| [p01_attention.py](p01_attention.py) | Attention Is All You Need | A model reverses a sequence, and fails without positions |
| [p02_lora.py](p02_lora.py) | LoRA | 12,037 trained values compared with 149,509 |
| [p03_adapters.py](p03_adapters.py) | Adapters | A frozen base keeps the old task |
| [p04_vit.py](p04_vit.py) | Vision Transformer | Patches as tokens, and the need for data |
| [p05_gan.py](p05_gan.py) | GAN | Mode collapse on 8 clusters |
| [p06_bert.py](p06_bert.py) | BERT | Context from both sides |
| [p07_diffusion.py](p07_diffusion.py) | DDPM | All 8 clusters |
| [p08_rag.py](p08_rag.py) | RAG | A retriever that learns from answers (LangChain) |
| [p09_moe.py](p09_moe.py) | Switch Transformer | A router that collapses, and the correction |
| [p10_rlhf.py](p10_rlhf.py) | InstructGPT | SFT, a reward model, and PPO |
| [p11_llama.py](p11_llama.py) | LLaMA | RMSNorm, SwiGLU, and RoPE against a GPT-2 style block |
| [p12_rope.py](p12_rope.py) | RoFormer | Only the distance is important |
| [p13_dpo.py](p13_dpo.py) | DPO | The same pairs with one loss |
| [p14_vae.py](p14_vae.py) | VAE | New digits from two numbers |

## A good sequence

1. Start with p01 and p12. They explain attention and positions.
2. Then do p02, p08, and p13. Interviewers frequently ask about LoRA, RAG, and DPO.
3. Do p05, p07, and p14 together. They are three methods to generate data.
4. Finish with the final project of Chapter 13. It joins seven papers in one small assistant.

## Notes

`shared.py`, `tuning.py`, and `preferences.py` hold code that more than one project uses.
Results can change a little on a different computer or with a different version of PyTorch.

---

[Back to the main page](../README.md)
