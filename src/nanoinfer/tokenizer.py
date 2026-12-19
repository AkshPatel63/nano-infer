import tiktoken
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


class GPT2Tokenizer:
    """GPT-2's byte-level BPE tokenizer, backed by tiktoken."""

    def __init__(self) -> None:
        self._enc = tiktoken.get_encoding("gpt2")

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """convert the text into list of token IDs"""
        if allow_special:
            return self._enc.encode(text, allowed_special={"<|endoftext|>"})
        return self._enc.encode(text, disallowed_special=())

    def decode(self, ids: list[int]) -> str:
        """Convert a list of token IDs back to text."""
        return self._enc.decode(ids)

    @property
    def eot_id(self) -> int:
        """ID of the end-of-text token."""
        return self._enc.eot_token

    @property
    def vocab_size(self) -> int:
        """Number of tokens in the vocabulary."""
        return self._enc.n_vocab


if __name__ == "__main__":
    tok = GPT2Tokenizer()
    ids = tok.encode("Hello, world")
    print(ids, repr(tok.decode(ids)))


class Qwen3Tokenizer:
    """Qwen3's byte-level BPE tokenizer, backed by HF tokenizers, plus its chat template."""

    def __init__(self, repo_id: str = "Qwen/Qwen3-0.6B") -> None:
        path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
        self._tok = Tokenizer.from_file(path)
        self.im_end_id = self._tok.token_to_id("<|im_end|>")
        self.endoftext_id = self._tok.token_to_id("<|endoftext|>")

    def encode(self, text: str) -> list[int]:
        """Convert text into a list of token IDs. Special tokens in the text become one ID each."""
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        """Convert a list of token IDs back to text."""
        return self._tok.decode(ids, skip_special_tokens=skip_special)

    @property
    def stop_ids(self) -> list[int]:
        """IDs that end generation: <|im_end|> closes a chat turn, <|endoftext|> ends a document."""
        return [self.im_end_id, self.endoftext_id]

    @property
    def vocab_size(self) -> int:
        """Number of tokens the tokenizer knows (smaller than the model's padded embedding table)."""
        return self._tok.get_vocab_size()

    def apply_chat_template(
        self,
        messages: list[dict],
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        """Format a chat the way Qwen3 was trained. Supports system/user/assistant turns, not tools."""
        text = ""
        for msg in messages:
            role, content = msg["role"], msg["content"]
            if role == "assistant" and "</think>" in content:
                content = content.split("</think>")[-1].lstrip("\n")
            text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
            if not enable_thinking:
                text += "<think>\n\n</think>\n\n"
        return text
