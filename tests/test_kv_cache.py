import torch

from nanoinfer.kv_cache import KVCache
from nanoinfer.models.gpt2 import CausalSelfAttention, GPT2Config


def test_empty_cache_has_length_zero():
    assert KVCache(n_layers=12).length == 0


def test_update_appends_along_the_token_dimension():
    cache = KVCache(n_layers=2)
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

        cache = KVCache(n_layers=1)  # just one attention layer here
        first = attn(x[:, :5], cache=cache, layer_idx=0)  # prefill: tokens 0-4
        last = attn(x[:, 5:], cache=cache, layer_idx=0)  # decode: token 5 only

    # Same answers, just computed in two steps (assert_close: tiny float gaps are ok).
    torch.testing.assert_close(first, full[:, :5])
    torch.testing.assert_close(last, full[:, 5:])
