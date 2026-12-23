"""Tests for our Qwen3 model: parameter counts and weight loading.

The loader tests use a tiny Qwen3 with random weights built by Hugging Face:
no download, fast enough for CI. The pretrained test loads Qwen3-0.6B
(1.5 GB download) and is marked slow:
    uv run pytest -m slow tests/test_qwen3.py -v
"""

import pytest
import torch
from transformers import Qwen3Config as HFConfig
from transformers import Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3RMSNorm

from nanoinfer.models.qwen3 import (
    MLP,
    Attention,
    Block,
    Qwen3Config,
    Qwen3Model,
    RMSNorm,
    load_hf_weights,
)
from nanoinfer.weights import load_hf_checkpoint

CFG = Qwen3Config()  # Qwen3-0.6B sizes


def n_params(module):
    return sum(p.numel() for p in module.parameters())


# --- Config ---


def test_default_config_matches_hub():
    assert Qwen3Config.from_pretrained("Qwen/Qwen3-0.6B") == CFG


def test_config_rejects_uneven_head_groups():
    with pytest.raises(ValueError):
        Qwen3Config(n_heads=6, n_kv_heads=4)


# --- Parameter counts (napkin math from Day 1) ---


def test_mlp_parameter_count():
    assert n_params(MLP(CFG)) == 3 * 1024 * 3072  # 9,437,184


def test_attention_parameter_count():
    # q, o: 1024x2048 each; k, v: 1024x1024 each; q_norm, k_norm: 128 each
    assert n_params(Attention(CFG)) == 6_291_712


def test_block_parameter_count():
    # attention + MLP + two RMSNorms of 1024
    assert n_params(Block(CFG)) == 15_730_944


# --- Loader, with a tiny random HF Qwen3 ---


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    hf_cfg = HFConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=True,
    )
    hf_sd = Qwen3ForCausalLM(hf_cfg).state_dict()
    return Qwen3Config.from_hf(hf_cfg.to_dict()), hf_sd


def test_loader_copies_every_weight(tiny):
    cfg, hf_sd = tiny
    model = Qwen3Model(cfg)
    load_hf_weights(model, hf_sd)
    ours = model.state_dict()
    for name, t in hf_sd.items():
        assert torch.equal(ours[name.removeprefix("model.")], t), name


def test_loader_keeps_weights_tied(tiny):
    cfg, hf_sd = tiny
    model = Qwen3Model(cfg)
    load_hf_weights(model, hf_sd)
    assert model.lm_head.weight is model.embed_tokens.weight


def test_loader_rejects_unexpected_weight(tiny):
    cfg, hf_sd = tiny
    bad = {**hf_sd, "model.extra.weight": torch.zeros(1)}
    with pytest.raises(KeyError, match="unexpected"):
        load_hf_weights(Qwen3Model(cfg), bad)


def test_loader_rejects_wrong_shape(tiny):
    cfg, hf_sd = tiny
    bad = {**hf_sd, "model.norm.weight": torch.zeros(cfg.emb_dim + 1)}
    with pytest.raises(ValueError, match="norm.weight"):
        load_hf_weights(Qwen3Model(cfg), bad)


def test_loader_rejects_missing_weight(tiny):
    cfg, hf_sd = tiny
    bad = dict(hf_sd)
    del bad["model.layers.1.mlp.up_proj.weight"]
    with pytest.raises(ValueError, match="missing"):
        load_hf_weights(Qwen3Model(cfg), bad)


def test_loader_rejects_untied_lm_head(tiny):
    cfg, hf_sd = tiny
    bad = {**hf_sd, "lm_head.weight": torch.randn_like(hf_sd["lm_head.weight"])}
    with pytest.raises(ValueError, match="differs"):
        load_hf_weights(Qwen3Model(cfg), bad)


# --- The real model ---


@pytest.mark.slow
def test_pretrained_weights_match_checkpoint():
    model = Qwen3Model.from_pretrained()
    assert n_params(model) == 596_049_920
    assert model.lm_head.weight is model.embed_tokens.weight
    ours = model.state_dict()
    for name, t in load_hf_checkpoint("Qwen/Qwen3-0.6B").items():
        assert torch.equal(ours[name.removeprefix("model.")], t.float()), name


# --- RMSNorm ---


def test_rmsnorm_gives_unit_rms():
    x = torch.randn(2, 5, 64) * 7
    y = RMSNorm(64)(x)  # weight starts at ones
    rms = y.pow(2).mean(-1).sqrt()
    torch.testing.assert_close(rms, torch.ones(2, 5))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_matches_hf(dtype):
    torch.manual_seed(0)
    ours, hf = RMSNorm(64).to(dtype), Qwen3RMSNorm(64, eps=1e-6).to(dtype)
    w = torch.randn(64).to(dtype)
    with torch.no_grad():
        ours.weight.copy_(w)
        hf.weight.copy_(w)
    x = torch.randn(2, 5, 64).to(dtype) * 3
    assert torch.equal(ours(x), hf(x))


# --- MLP ---


def test_mlp_is_per_token():
    """Each token goes through the MLP on its own: no mixing across positions."""
    cfg = Qwen3Config(emb_dim=64, hidden_dim=96)
    mlp = MLP(cfg)
    x = torch.randn(1, 5, 64)
    torch.testing.assert_close(mlp(x)[:, 2], mlp(x[:, 2:3])[:, 0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mlp_matches_hf(dtype):
    torch.manual_seed(0)
    hf_cfg = HFConfig(hidden_size=64, intermediate_size=96)
    hf = Qwen3MLP(hf_cfg).to(dtype)
    ours = MLP(Qwen3Config.from_hf(hf_cfg.to_dict())).to(dtype)
    ours.load_state_dict(hf.state_dict())
    x = torch.randn(2, 5, 64).to(dtype)
    assert torch.equal(ours(x), hf(x))
