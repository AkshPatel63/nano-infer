import json
from dataclasses import dataclass

from huggingface_hub import hf_hub_download


@dataclass
class Qwen3Config:
    """Hyperparameters of a Qwen3 dense model. Defaults are Qwen3-0.6B."""

    vocab_size: int = 151936  # padded; the tokenizer only uses 151669
    context_length: int = 40960
    emb_dim: int = 1024
    n_heads: int = 16  # query heads
    n_kv_heads: int = 8  # key/value heads, shared between query heads
    head_dim: int = 128  # its own field: 16 * 128 = 2048, not emb_dim
    hidden_dim: int = 3072  # SwiGLU width
    n_layers: int = 28
    rope_theta: float = 1_000_000.0
    rms_eps: float = 1e-6
    tie_embeddings: bool = True

    def __post_init__(self):
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )

    @property
    def group_size(self):
        """Query heads per key/value head (16 / 8 = 2 for Qwen3-0.6B)."""
        return self.n_heads // self.n_kv_heads

    @classmethod
    def from_hf(cls, hf):
        """Build from a Hugging Face config dict."""
        # config.json has rope_theta at the top level; newer transformers
        # versions keep it inside rope_parameters.
        rope_theta = hf.get("rope_theta") or hf["rope_parameters"]["rope_theta"]
        return cls(
            vocab_size=hf["vocab_size"],
            context_length=hf["max_position_embeddings"],
            emb_dim=hf["hidden_size"],
            n_heads=hf["num_attention_heads"],
            n_kv_heads=hf["num_key_value_heads"],
            head_dim=hf["head_dim"],
            hidden_dim=hf["intermediate_size"],
            n_layers=hf["num_hidden_layers"],
            rope_theta=rope_theta,
            rms_eps=hf["rms_norm_eps"],
            tie_embeddings=hf["tie_word_embeddings"],
        )

    @classmethod
    def from_pretrained(cls, repo_id="Qwen/Qwen3-0.6B"):
        """Download config.json from the Hub (cached) and build the config."""
        path = hf_hub_download(repo_id=repo_id, filename="config.json")
        with open(path) as f:
            return cls.from_hf(json.load(f))
