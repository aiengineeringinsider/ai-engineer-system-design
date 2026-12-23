"""Check the main claim of each project. Run: python -m pytest test_papers.py   (about 5 minutes)"""
import importlib
import pytest

pytest.importorskip("torch")


def run(name):
    return importlib.import_module(name).main()


def test_attention_needs_positions():
    r = run("p01_attention"); assert r["acc"] > 0.95 and r["acc_no"] < 0.5

def test_lora_is_small_and_merges():
    r = run("p02_lora"); assert r["LoRA rank 8"][0] > 0.94 and r["merge_error"] < 1e-3

def test_adapters_keep_the_old_task():
    r = run("p03_adapters"); assert r["adapter size 16"][2] > r["full fine-tuning"][2]

def test_vit_needs_positions():
    r = run("p04_vit"); assert r["patch 2x2"] > 0.92 and r["no positions"] < 0.85

def test_diffusion_covers_more_than_gan():
    gan = run("p05_gan"); ddpm = run("p07_diffusion")
    assert ddpm["modes"] == 8 and min(m for m, _, _ in gan) < 8

def test_bert_uses_both_sides():
    r = run("p06_bert"); assert r["both sides"]["animal"] > 0.95 and r["left side only"]["animal"] < 0.4

def test_rag_learns_from_answers():
    r = run("p08_rag"); assert r["after"] > r["before"] and r["updated"]

def test_moe_balance_loss():
    r = run("p09_moe"); assert max(r["no balance loss"][1]) > max(r["balance loss"][1])

def test_ppo_and_dpo_improve():
    ppo, dpo = run("p10_rlhf"), run("p13_dpo")
    assert ppo[0.2]["true"] > ppo["SFT"]["true"] and dpo[0.3]["true"] > dpo["SFT"]["true"]
    assert ppo[0.0]["unique"] < ppo[1.0]["unique"]

def test_rope_sees_distance():
    r = run("p12_rope"); assert r["check"] < 1e-3 and r["RoPE"][128] > 0.95 > r["learned positions"][128]

def test_llama_block():
    r = run("p11_llama"); assert r["LLaMA style, 192"][0] < r["LLaMA style, 48"][0]

def test_vae_kl_formula():
    a, b = run("p14_vae")["kl"]; assert abs(a - b) < 0.01
