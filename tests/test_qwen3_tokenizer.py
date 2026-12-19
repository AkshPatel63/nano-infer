import pytest
from transformers import AutoTokenizer

from nanoinfer.tokenizer import Qwen3Tokenizer

REPO = "Qwen/Qwen3-0.6B"

TEXTS = [
    "Hello world",
    " leading space and  double  spaces",
    "def f(x):\n    return x",
    "héllo 🙂 日本語",
    "<|im_start|>user\nHi<|im_end|>",
    "",
]

CHATS = [
    [{"role": "user", "content": "Hi"}],
    [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is 2+2?"},
    ],
    [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "content": "<think>\nThe user greets me.\n</think>\n\nHello!",
        },
        {"role": "user", "content": "How are you?"},
    ],
]


@pytest.fixture(scope="module")
def toks():
    return Qwen3Tokenizer(REPO), AutoTokenizer.from_pretrained(REPO)


@pytest.mark.parametrize("text", TEXTS)
def test_encode_matches_hf(toks, text):
    nano, hf = toks
    assert nano.encode(text) == hf.encode(text)


@pytest.mark.parametrize("text", TEXTS)
def test_decode_round_trip(toks, text):
    nano, _ = toks
    assert nano.decode(nano.encode(text)) == text


@pytest.mark.parametrize("enable_thinking", [False, True])
@pytest.mark.parametrize("messages", CHATS)
def test_chat_template_matches_hf(toks, messages, enable_thinking):
    nano, hf = toks
    expected = hf.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    assert (
        nano.apply_chat_template(messages, enable_thinking=enable_thinking) == expected
    )


def test_stop_ids_match_hf(toks):
    nano, hf = toks
    expected = [
        hf.convert_tokens_to_ids("<|im_end|>"),
        hf.convert_tokens_to_ids("<|endoftext|>"),
    ]
    assert nano.stop_ids == expected
