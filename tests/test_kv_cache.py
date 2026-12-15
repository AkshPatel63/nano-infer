import pytest
import torch

from nanoinfer.kv_cache import KVCache
from nanoinfer.models.gpt2 import CausalSelfAttention, GPT2Config, GPT2Model


def test_empty_cache_has_length_zero():
    assert KVCache(n_layers=12, max_len=1024).length == 0


def test_update_appends_along_the_token_dimension():
    cache = KVCache(n_layers=2, max_len=16)  # 16 slots: plenty for 6 tokens
    k1, v1 = torch.randn(1, 12, 5, 64), torch.randn(1, 12, 5, 64)  # prefill 5 tokens
    k2, v2 = torch.randn(1, 12, 1, 64), torch.randn(1, 12, 1, 64)  # 1 decode token

    cache.update(0, k1, v1)
    k_all, v_all = cache.update(0, k2, v2)

    assert k_all.shape == (1, 12, 6, 64)
    torch.testing.assert_close(k_all[:, :, :5], k1)  # old tokens untouched
    torch.testing.assert_close(k_all[:, :, 5:], k2)  # new token at the end
    torch.testing.assert_close(v_all[:, :, 5:], v2)
    assert cache.length == 6


def test_attention_with_cache_matches_full_pass():
    """Prefill 5 tokens + decode 1 through the cache == 6 tokens in one go."""
    torch.manual_seed(0)  # random weights and input, same every run
    cfg = GPT2Config()
    attn = CausalSelfAttention(cfg).eval()
    x = torch.randn(1, 6, cfg.emb_dim)  # 6 fake token vectors

    with torch.no_grad():
        full = attn(x)  # reference: all 6 tokens at once, no cache

        cache = KVCache(n_layers=1, max_len=16)  # just one attention layer here
        first = attn(x[:, :5], cache=cache, layer_idx=0)  # prefill: tokens 0-4
        last = attn(x[:, 5:], cache=cache, layer_idx=0)  # decode: token 5 only

    # Same answers, just computed in two steps (assert_close: tiny float gaps are ok).
    torch.testing.assert_close(first, full[:, :5])
    torch.testing.assert_close(last, full[:, 5:])


def test_model_with_cache_matches_full_pass():
    """Prefill 6 tokens + decode 2 (one at a time) == all 8 tokens in one pass."""
    torch.manual_seed(0)
    cfg = GPT2Config(n_layers=2)  # small and fast; random weights are fine here
    model = GPT2Model(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 8))  # 8 random token ids

    with torch.no_grad():
        full = model(idx)  # reference: (1, 8, vocab), no cache

        cache = KVCache(cfg.n_layers, cfg.context_length)
        prefill = model(idx[:, :6], cache=cache)  # tokens 0-5, positions 0-5
        step1 = model(idx[:, 6:7], cache=cache)  # token 6, position 6
        step2 = model(idx[:, 7:8], cache=cache)  # token 7, position 7

    # Two decode steps check that positions keep moving forward.
    # Looser tolerance: different matmul shapes round differently (~1e-4).
    tol = {"atol": 1e-4, "rtol": 1e-4}
    torch.testing.assert_close(prefill, full[:, :6], **tol)
    torch.testing.assert_close(step1, full[:, 6:7], **tol)
    torch.testing.assert_close(step2, full[:, 7:8], **tol)
    assert cache.length == 8


def test_each_layer_counts_its_own_tokens():
    """12 layers writing the same 5 tokens is still 5 tokens, not 60."""
    cache = KVCache(n_layers=2, max_len=16)
    k = torch.randn(1, 2, 5, 8)  # (B, heads, T, head_dim), small on purpose
    cache.update(0, k, k)  # layer 0 writes slots 0-4
    cache.update(1, k, k)  # layer 1 writes ITS slots 0-4
    assert cache.length == 5


def test_update_reuses_the_same_buffer():
    """Decode writes into the preallocated buffer; nothing is reallocated."""
    cache = KVCache(n_layers=1, max_len=16)
    k1 = torch.randn(1, 2, 5, 8)
    k_all, _ = cache.update(0, k1, k1)  # prefill
    ptr = k_all.data_ptr()  # memory address of the buffer
    k2 = torch.randn(1, 2, 1, 8)
    k_all, _ = cache.update(0, k2, k2)  # decode 1 token
    assert k_all.data_ptr() == ptr  # same memory: no torch.cat copy


def test_update_past_capacity_raises():
    cache = KVCache(n_layers=1, max_len=4)
    k = torch.randn(1, 2, 3, 8)
    cache.update(0, k, k)  # 3 of 4 slots used
    with pytest.raises(ValueError, match="KV cache full"):
        cache.update(0, torch.randn(1, 2, 2, 8), torch.randn(1, 2, 2, 8))  # 3 + 2 > 4
