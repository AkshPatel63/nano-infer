"""Tests for our Qwen3 model: parameter counts and weight loading.

The loader tests use a tiny Qwen3 with random weights built by Hugging Face:
no download, fast enough for CI. The pretrained test loads Qwen3-0.6B
(1.5 GB download) and is marked slow:
    uv run pytest -m slow tests/test_qwen3.py -v
"""

import pytest
import torch
from transformers import AutoConfig, Qwen3ForCausalLM
from transformers import Qwen3Config as HFConfig
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
)

from nanoinfer.generate import generate
from nanoinfer.kv_cache import KVCache, StaticKVCache
from nanoinfer.models.qwen3 import (
    MLP,
    Attention,
    Block,
    Qwen3Config,
    Qwen3Model,
    RMSNorm,
    apply_rope,
    load_hf_weights,
    rope_tables,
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


# --- RoPE ---


@pytest.fixture(scope="module")
def hf_rope():
    return Qwen3RotaryEmbedding(AutoConfig.from_pretrained("Qwen/Qwen3-0.6B"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("start, T", [(0, 7), (5, 1), (40_000, 3)])
def test_rope_matches_hf(hf_rope, dtype, start, T):
    """Prefill (from 0), a decode step (one token at 5), and far positions."""
    cos, sin = rope_tables(CFG.head_dim, CFG.context_length, CFG.rope_theta)
    torch.manual_seed(0)
    x = torch.randn(2, CFG.n_heads, T, CFG.head_dim).to(dtype)
    pos = torch.arange(start, start + T)[None].expand(2, -1)
    expected, _ = apply_rotary_pos_emb(x, x, *hf_rope(x, pos))
    ours = apply_rope(x, cos[start : start + T], sin[start : start + T])
    assert torch.equal(ours, expected)


def test_rope_keeps_length():
    """A rotation only changes direction, never length."""
    cos, sin = rope_tables(64, 100, 1e6)
    x = torch.randn(1, 2, 100, 64)
    torch.testing.assert_close(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1))


def test_rope_scores_depend_only_on_distance():
    """q at m, k at n: the score depends on n - m, not on where they sit."""
    cos, sin = rope_tables(64, 200, 1e6)
    q, k = torch.randn(64), torch.randn(64)

    def score(m, n):
        return apply_rope(q, cos[m], sin[m]) @ apply_rope(k, cos[n], sin[n])

    torch.testing.assert_close(score(3, 1), score(103, 101))
    assert not torch.allclose(score(3, 1), score(3, 2))  # distance changes it


# --- Attention ---


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_attention_matches_hf(dtype):
    """4 q heads, 2 kv heads: also checks the GQA pairing (h // group_size)."""
    torch.manual_seed(0)
    hf_cfg = HFConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=32
    )
    hf_cfg._attn_implementation = "eager"
    hf = Qwen3Attention(hf_cfg, layer_idx=0).to(dtype)
    with torch.no_grad():  # QK-norm weights start at ones; make them matter
        hf.q_norm.weight.normal_()
        hf.k_norm.weight.normal_()
    cfg = Qwen3Config.from_hf(hf_cfg.to_dict())
    ours = Attention(cfg).to(dtype)
    ours.load_state_dict(hf.state_dict())

    T = 6
    x = torch.randn(2, T, 64).to(dtype)
    pos = torch.arange(T)[None].expand(2, -1)
    rope = Qwen3RotaryEmbedding(hf_cfg)(x, pos)
    mask = torch.full((T, T), float("-inf")).triu(1).to(dtype)[None, None]
    expected, _ = hf(x, position_embeddings=rope, attention_mask=mask)

    cos, sin = rope_tables(cfg.head_dim, T, cfg.rope_theta)
    assert torch.equal(ours(x, cos, sin), expected)


def test_attention_is_causal():
    """Changing later tokens must not change the outputs of earlier ones."""
    cfg = Qwen3Config(emb_dim=64, n_heads=4, n_kv_heads=2, head_dim=32)
    attn = Attention(cfg)
    cos, sin = rope_tables(cfg.head_dim, 6, cfg.rope_theta)
    x = torch.randn(1, 6, 64)
    y = x.clone()
    y[:, 4:] = torch.randn(1, 2, 64)  # change only the last two tokens
    torch.testing.assert_close(attn(x, cos, sin)[:, :4], attn(y, cos, sin)[:, :4])


# --- Block ---


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_block_matches_hf(dtype):
    torch.manual_seed(0)
    hf_cfg = HFConfig(
        hidden_size=64,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )
    hf_cfg._attn_implementation = "eager"
    hf = Qwen3DecoderLayer(hf_cfg, layer_idx=0).to(dtype)
    with torch.no_grad():  # all four norms start at ones; make each one matter
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.normal_()
    cfg = Qwen3Config.from_hf(hf_cfg.to_dict())
    ours = Block(cfg).to(dtype)
    ours.load_state_dict(hf.state_dict())

    T = 6
    x = torch.randn(2, T, 64).to(dtype)
    pos = torch.arange(T)[None].expand(2, -1)
    rope = Qwen3RotaryEmbedding(hf_cfg)(x, pos)
    mask = torch.full((T, T), float("-inf")).triu(1).to(dtype)[None, None]
    expected = hf(x, attention_mask=mask, position_embeddings=rope)

    cos, sin = rope_tables(cfg.head_dim, T, cfg.rope_theta)
    assert torch.equal(ours(x, cos, sin), expected)


# --- KV cache ---


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        emb_dim=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        hidden_dim=96,
        n_layers=2,
    )
    return Qwen3Model(cfg).eval()


def test_cache_matches_full_forward(tiny_model):
    """Prefill 5 tokens, then decode 4 one at a time: same logits as one full pass."""
    torch.manual_seed(1)
    idx = torch.randint(0, 128, (2, 9))
    cache = KVCache(tiny_model.cfg.n_layers, max_len=16)
    with torch.no_grad():
        full = tiny_model(idx)
        steps = [tiny_model(idx[:, :5], cache=cache)]  # prefill
        for t in range(5, 9):
            steps.append(tiny_model(idx[:, t : t + 1], cache=cache))  # decode
    torch.testing.assert_close(torch.cat(steps, dim=1), full)


def test_cache_stores_kv_heads_not_q_heads(tiny_model):
    """GQA: the cache holds the 2 kv heads, not the 4 repeated q heads."""
    cache = KVCache(tiny_model.cfg.n_layers, max_len=16)
    with torch.no_grad():
        tiny_model(torch.randint(0, 128, (1, 5)), cache=cache)
    assert cache.length == 5
    assert tuple(cache.k[0][:, :, : cache.length].shape) == (1, 2, 5, 32)


def make_static_cache(model, batch, max_len=16):
    cfg = model.cfg
    return StaticKVCache(
        cfg.n_layers,
        batch,
        cfg.n_kv_heads,
        max_len,
        cfg.head_dim,
        torch.float32,
        "cpu",
    )


def test_static_cache_matches_full_forward(tiny_model):
    """Full buffer + mask, positions as tensors: same logits as one full pass."""
    torch.manual_seed(1)
    idx = torch.randint(0, 128, (2, 9))
    cache = make_static_cache(tiny_model, batch=2)
    with torch.no_grad():
        full = tiny_model(idx)
        steps = [tiny_model(idx[:, :5], cache=cache, positions=torch.arange(5))]
        for t in range(5, 9):
            pos = torch.tensor([t])
            steps.append(tiny_model(idx[:, t : t + 1], cache=cache, positions=pos))
    torch.testing.assert_close(torch.cat(steps, dim=1), full)


def test_static_cache_never_moves(tiny_model):
    """What CUDA graphs need: same buffer address and shape after every update."""
    cache = make_static_cache(tiny_model, batch=1)
    ptr, shape = cache.k[0].data_ptr(), cache.k[0].shape
    with torch.no_grad():
        tiny_model(
            torch.randint(0, 128, (1, 5)), cache=cache, positions=torch.arange(5)
        )
        tiny_model(
            torch.randint(0, 128, (1, 1)), cache=cache, positions=torch.tensor([5])
        )
    assert cache.k[0].data_ptr() == ptr
    assert cache.k[0].shape == shape


def test_generate_static_matches_dynamic(tiny_model):
    """Greedy tokens are identical with the static and the growing cache."""
    torch.manual_seed(2)
    idx = torch.randint(0, 128, (1, 5))
    dynamic = generate(tiny_model, idx, max_new_tokens=10)
    static = generate(tiny_model, idx, max_new_tokens=10, static_cache=True)
    assert torch.equal(dynamic, static)


def test_last_n_keeps_only_last_rows(tiny_model):
    """last_n=1 gives the full pass's last row; last_n=3 its last 3 rows."""
    idx = torch.randint(0, 128, (2, 7))
    with torch.no_grad():
        full = tiny_model(idx)
        torch.testing.assert_close(tiny_model(idx, last_n=1), full[:, -1:])
        torch.testing.assert_close(tiny_model(idx, last_n=3), full[:, -3:])
