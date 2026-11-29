import torch

from nanoinfer.kv_cache import KVCache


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