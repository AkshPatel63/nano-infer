"""Check that our Qwen3 computes exactly what Hugging Face's Qwen3 computes.

Every test puts the same weights into our model (nano) and Hugging Face's
reference model (hf), feeds both the same tokens, and compares the logits.

- The tiny random test needs no download and runs in CI on every push.
- The pretrained tests use Qwen3-0.6B (1.5 GB download, ~7 GB RAM at peak).
  They're marked slow. Run them, with details printed, using:
  uv run pytest -m slow tests/test_qwen3_matches_hf.py -v -s
"""

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen3ForCausalLM
from transformers import Qwen3Config as HFConfig

from nanoinfer.generate import generate
from nanoinfer.models.qwen3 import Qwen3Config, Qwen3Model, load_hf_weights
from nanoinfer.tokenizer import Qwen3Tokenizer

REPO = "Qwen/Qwen3-0.6B"

PROMPTS = {
    "history": "In 1905, Albert Einstein published four papers that",
    "chat": [{"role": "user", "content": "What is the capital of France?"}],
    "code": 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
}


def encode(tok, prompt):
    """Plain text as is; a chat (list of messages) through the chat template."""
    if isinstance(prompt, list):
        prompt = tok.apply_chat_template(prompt)
    return torch.tensor([tok.encode(prompt)])


def load_hf(dtype):
    return AutoModelForCausalLM.from_pretrained(
        REPO, dtype=dtype, attn_implementation="eager"
    ).eval()


# --- Shared models: each is loaded once, and only if a test needs it ---


@pytest.fixture(scope="module")
def tok():
    return Qwen3Tokenizer(REPO)


@pytest.fixture(scope="module")
def hf_qwen3():
    return load_hf(torch.float32)


@pytest.fixture(scope="module")
def nano_qwen3():
    return Qwen3Model.from_pretrained(REPO)


# --- Fast test (runs in CI) ---


def test_tiny_random_model_matches_hf():
    """A tiny Qwen3 with random weights: checks our loader and wiring, fast."""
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
        attn_implementation="eager",
    )
    hf = Qwen3ForCausalLM(hf_cfg).eval()
    nano = Qwen3Model(Qwen3Config.from_hf(hf_cfg.to_dict())).eval()
    load_hf_weights(nano, hf.state_dict())

    idx = torch.randint(0, 128, (2, 10))
    with torch.no_grad():
        torch.testing.assert_close(nano(idx), hf(idx).logits, atol=1e-5, rtol=1e-5)


# --- Slow tests (real Qwen3-0.6B) ---


@pytest.mark.slow
@pytest.mark.parametrize("prompt", PROMPTS.values(), ids=PROMPTS.keys())
def test_pretrained_logits_match_hf(prompt, tok, hf_qwen3, nano_qwen3):
    """fp32: same tokens in, same scores out, for every position."""
    idx = encode(tok, prompt)
    with torch.no_grad():
        nano_logits = nano_qwen3(idx)
        hf_logits = hf_qwen3(idx).logits

    gap = (nano_logits - hf_logits).abs().max().item()
    print(f"\n\n  PROMPT  {prompt!r}")
    print(f"  TOKENS  {idx.shape[1]}")
    print(f"  GAP     {gap:.2e}  (largest difference between nano and hf scores)")
    torch.testing.assert_close(nano_logits, hf_logits, atol=1e-4, rtol=1e-4)


@pytest.mark.slow
def test_pretrained_bf16_matches_hf(tok):
    """bf16 on both sides: scores close, and the same top token at every position."""
    hf = load_hf(torch.bfloat16)
    nano = Qwen3Model.from_pretrained(REPO, dtype=torch.bfloat16)
    for name, prompt in PROMPTS.items():
        idx = encode(tok, prompt)
        with torch.no_grad():
            nano_logits = nano(idx).float()
            hf_logits = hf(idx).logits.float()

        gap = (nano_logits - hf_logits).abs().max().item()
        print(f"\n  {name:8s} TOKENS {idx.shape[1]:3d}  GAP {gap:.2e}")
        assert torch.equal(nano_logits.argmax(-1), hf_logits.argmax(-1)), name
        torch.testing.assert_close(nano_logits, hf_logits, atol=1e-1, rtol=1e-2)


@pytest.mark.slow
@pytest.mark.parametrize("prompt", PROMPTS.values(), ids=PROMPTS.keys())
def test_greedy_generation_matches_hf(prompt, tok, hf_qwen3, nano_qwen3):
    """Greedy generation: our loop must produce exactly the same tokens as HF's."""
    idx = encode(tok, prompt)
    with torch.no_grad():
        expected = hf_qwen3.generate(
            idx,
            attention_mask=torch.ones_like(idx),
            max_new_tokens=50,
            do_sample=False,  # Qwen3's generation_config samples by default
            temperature=None,
            top_p=None,
            top_k=None,
            eos_token_id=tok.stop_ids,
            pad_token_id=tok.endoftext_id,
        )
    actual = generate(nano_qwen3, idx, max_new_tokens=50, eos_id=tok.stop_ids)

    n_prompt = idx.shape[1]
    nano_new = actual[0, n_prompt:].tolist()
    hf_new = expected[0, n_prompt:].tolist()
    print(f"\n\n  PROMPT  {prompt!r}")
    print(f"  NANO    {tok.decode(nano_new)!r}")
    print(f"  HF      {tok.decode(hf_new)!r}")
    assert nano_new == hf_new
