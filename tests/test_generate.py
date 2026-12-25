"""Tests for the generation loop, using a tiny random GPT-2."""

import pytest
import torch

import nanoinfer.generate as gen_module
from nanoinfer.generate import generate
from nanoinfer.models.gpt2 import GPT2Config, GPT2Model


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    cfg = GPT2Config(
        vocab_size=100, context_length=32, emb_dim=32, n_heads=4, n_layers=2
    )
    return GPT2Model(cfg).eval()


def test_adds_new_tokens_and_keeps_prompt(tiny_model):
    idx = torch.tensor([[1, 2, 3]])
    out = generate(tiny_model, idx, max_new_tokens=5)
    assert out.shape == (1, 8)  # 3 prompt tokens + 5 new
    assert torch.equal(out[:, :3], idx)  # prompt unchanged at the front


def test_greedy_is_deterministic(tiny_model):
    idx = torch.tensor([[1, 2, 3]])
    out1 = generate(tiny_model, idx, max_new_tokens=5)
    out2 = generate(tiny_model, idx, max_new_tokens=5)
    assert torch.equal(out1, out2)  # no randomness in greedy


def test_stops_at_eos(tiny_model):
    idx = torch.tensor([[1, 2, 3]])
    first = generate(tiny_model, idx, max_new_tokens=1)[0, -1].item()
    out = generate(tiny_model, idx, max_new_tokens=10, eos_id=first)
    assert out.shape == (1, 4)  # stopped right after the "EOS" token


def test_handles_prompt_longer_than_context(tiny_model):
    idx = torch.randint(0, 100, (1, 40))  # 40 tokens > context of 32
    out = generate(tiny_model, idx, max_new_tokens=3)
    assert out.shape == (1, 43)  # cropping kept it running


def test_sampling_with_seed_is_reproducible(tiny_model):
    idx = torch.tensor([[1, 2, 3]])
    a = generate(
        tiny_model, idx, max_new_tokens=10, temperature=1.0, top_p=0.9, seed=42
    )
    b = generate(
        tiny_model, idx, max_new_tokens=10, temperature=1.0, top_p=0.9, seed=42
    )
    assert torch.equal(a, b)


@pytest.mark.parametrize(
    "prompt_len, new_tokens",
    [
        (3, 10),  # short: prefill + decode
        (3, 40),  # grows past the context (32): hits the re-prefill path
        (40, 3),  # prompt longer than the context: cropped prefill
    ],
)
def test_cached_matches_naive_greedy(tiny_model, prompt_len, new_tokens):
    torch.manual_seed(1)
    idx = torch.randint(0, 100, (1, prompt_len))
    naive = generate(tiny_model, idx, new_tokens, use_cache=False)
    cached = generate(tiny_model, idx, new_tokens, use_cache=True)
    assert torch.equal(naive, cached)  # token ids: must be exactly equal


def test_cached_matches_naive_sampling(tiny_model):
    idx = torch.tensor([[1, 2, 3]])
    kwargs = {"temperature": 1.0, "top_p": 0.9, "seed": 7}
    naive = generate(tiny_model, idx, 20, use_cache=False, **kwargs)
    cached = generate(tiny_model, idx, 20, use_cache=True, **kwargs)
    assert torch.equal(naive, cached)  # same seed, same draws, same tokens


def test_stops_at_any_id_in_a_list(tiny_model):
    idx = torch.tensor([[1, 2, 3]])
    first = generate(tiny_model, idx, max_new_tokens=1)[0, -1].item()
    out = generate(tiny_model, idx, max_new_tokens=10, eos_id=[first + 1, first])
    assert out.shape == (
        1,
        4,
    )  # stopped right after the first token, which is in the list


def test_cache_sized_to_prompt_plus_new_tokens(tiny_model, monkeypatch):
    """The cache gets prompt + new token slots, not the whole context length."""
    sizes = []
    real_cache = gen_module.KVCache

    def recording_cache(n_layers, max_len):
        sizes.append(max_len)
        return real_cache(n_layers, max_len)

    monkeypatch.setattr(gen_module, "KVCache", recording_cache)
    generate(tiny_model, torch.tensor([[1, 2, 3, 4, 5]]), max_new_tokens=3)
    assert sizes == [8]  # 5 prompt + 3 new, not 32
