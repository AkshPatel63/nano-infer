"""Qwen3 (dense), written from scratch."""

import json
from dataclasses import dataclass

import torch
from huggingface_hub import hf_hub_download
from torch import nn

from nanoinfer.weights import load_hf_checkpoint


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


class RMSNorm(nn.Module):
    """RMS normalization: scale by 1/rms(x), then by a learned weight. No mean, no bias."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()  # normalize in fp32, even for a bf16 model
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)  # cast back, then scale (same order as HF)


class MLP(nn.Module):
    """SwiGLU feed-forward: down(silu(gate(x)) * up(x))."""

    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(
            cfg.emb_dim, cfg.hidden_dim, bias=False
        )  # 1024 -> 3072
        self.up_proj = nn.Linear(
            cfg.emb_dim, cfg.hidden_dim, bias=False
        )  # 1024 -> 3072
        self.down_proj = nn.Linear(
            cfg.hidden_dim, cfg.emb_dim, bias=False
        )  # 3072 -> 1024

    def forward(self, x):
        # (B, T, 1024) -> gate, up: (B, T, 3072) down proj -> (B, T, 1024)
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


def rope_tables(head_dim, context_length, theta):
    """Precompute RoPE cos and sin for every position: each (context_length, head_dim), fp32."""
    # one frequency per pair
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim)
    )

    positions = torch.arange(context_length, dtype=torch.float)
    angles = positions[:, None] * inv_freq[None, :]  # (context_length, head_dim/2)
    angles = torch.cat((angles, angles), dim=-1)  # written twice: half-split pairing

    return angles.cos(), angles.sin()


def rotate_half(x):
    """[x1 | x2] -> [-x2 | x1], over the last dim."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    """Rotate x (B, H, T, head_dim) by its positions; cos, sin are (T, head_dim)."""
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    """Grouped-query attention: n_heads query heads share n_kv_heads key/value heads."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.q_proj = nn.Linear(
            cfg.emb_dim, cfg.n_heads * cfg.head_dim, bias=False
        )  # 1024 -> 2048
        self.k_proj = nn.Linear(
            cfg.emb_dim, cfg.n_kv_heads * cfg.head_dim, bias=False
        )  # 1024 -> 1024
        self.v_proj = nn.Linear(
            cfg.emb_dim, cfg.n_kv_heads * cfg.head_dim, bias=False
        )  # 1024 -> 1024
        self.o_proj = nn.Linear(
            cfg.n_heads * cfg.head_dim, cfg.emb_dim, bias=False
        )  # 2048 -> 1024
        self.q_norm = RMSNorm(
            cfg.head_dim, cfg.rms_eps
        )  # per head, shared across heads
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_eps)

    def forward(self, x, cos, sin, cache=None, layer_idx=None, positions=None):
        """x: (B, T, emb_dim); cos, sin: (T, head_dim), the rows for x's positions.

        positions: (T,) absolute positions of the new tokens. Needed with a
        StaticKVCache; otherwise the new tokens are taken to be the last T slots.
        """
        B, T, _ = x.shape
        H, KV, D = self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.head_dim

        # project, split into heads, QK-norm each head over its own D dims
        q = self.q_norm(self.q_proj(x).view(B, T, H, D))  # (B, T, 16, 128)
        k = self.k_norm(self.k_proj(x).view(B, T, KV, D))  # (B, T, 8, 128)
        v = self.v_proj(x).view(B, T, KV, D)  # (B, T, 8, 128)

        # heads next to batch, rotate q and k by their positions
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:
            # store the new tokens' k, v (8 heads, k already rotated); get the keys back:
            # KVCache -> filled slots only, StaticKVCache -> the whole max_len buffer
            k, v = cache.update(layer_idx, k, v, positions)  # (B, 8, T_k, 128)

        k = k.repeat_interleave(self.cfg.group_size, dim=1)  # (B, 16, T_k, 128)
        v = v.repeat_interleave(self.cfg.group_size, dim=1)

        T_k = k.shape[2]  # key slots we score against
        if positions is None:  # no cache, or a growing one: new tokens are the last T
            positions = torch.arange(T_k - T, T_k, device=x.device)
        scores = (q @ k.transpose(-2, -1)) * D**-0.5  # (B, 16, T, T_k)

        # one rule for every case: key slot j is visible to the query at position p
        # only if j <= p (causal, and hides a static cache's empty future slots)
        mask = torch.arange(T_k, device=x.device) > positions[:, None]  # (T, T_k)
        scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)  # sum in fp32
        out = weights @ v  # (B, 16, T, 128)
        out = out.transpose(1, 2).reshape(B, T, H * D)  # merge heads: (B, T, 2048)
        return self.o_proj(out)  # (B, T, 1024)


class Block(nn.Module):
    """One transformer layer: pre-norm attention, then pre-norm MLP, each with a residual."""

    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.emb_dim, cfg.rms_eps)  # like GPT-2's ln_1
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(
            cfg.emb_dim, cfg.rms_eps
        )  # like ln_2 (still pre-norm)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, cache=None, layer_idx=None, positions=None):
        attn_in = self.input_layernorm(x)
        x = x + self.self_attn(attn_in, cos, sin, cache, layer_idx, positions)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3Model(nn.Module):
    """Qwen3 dense decoder: embeddings -> n_layers blocks -> final norm -> lm_head."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(
            cfg.vocab_size, cfg.emb_dim
        )  # like GPT-2's wte; no wpe (RoPE)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.emb_dim, cfg.rms_eps)  # like ln_f
        self.lm_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # RoPE cos/sin for every position, shared by all layers; not in state_dict
        cos, sin = rope_tables(cfg.head_dim, cfg.context_length, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)  # (context_length, head_dim)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, idx, cache=None, positions=None, last_n=None):
        """idx: (B, T) token ids -> logits (B, T, vocab_size).

        positions: (T,) long tensor of absolute positions. Required with a
        StaticKVCache (it has no counter); otherwise worked out here.
        last_n: keep only the last n rows before lm_head (None = all rows).
        """
        _, T = idx.shape
        if positions is None:
            # read ONCE, before any layer runs: layer 0's update would change it
            start_pos = cache.length if cache is not None else 0
            if start_pos + T > self.cfg.context_length:
                raise ValueError(
                    f"sequence length {start_pos + T} exceeds "
                    f"context length {self.cfg.context_length}"
                )
            positions = torch.arange(start_pos, start_pos + T, device=idx.device)

        # this call's rows of the RoPE table (an index, not a slice: no Python ints)
        cos, sin = self.cos[positions], self.sin[positions]  # (T, head_dim)

        x = self.embed_tokens(idx)  # (B, T, emb_dim); no wpe, position is RoPE
        for i, block in enumerate(self.layers):  # i = this layer's slot in the cache
            x = block(x, cos, sin, cache, i, positions)
        x = self.norm(x)
        if last_n is not None:
            x = x[:, -last_n:, :]  # (B, last_n, 1024)
        return self.lm_head(x)  # (B, last_n or T, vocab_size)

    @classmethod
    def from_pretrained(cls, repo_id="Qwen/Qwen3-0.6B", dtype=torch.float32):
        """Build the model from the Hub: config, then weights, then cast to
        dtype."""
        model = cls(Qwen3Config.from_pretrained(repo_id))
        load_hf_weights(model, load_hf_checkpoint(repo_id))
        return model.to(dtype).eval()


def load_hf_weights(model, hf):
    """Copy a Hugging Face Qwen3 state dict into our model, with strict checks."""
    sd = model.state_dict()  # shares memory with the model's parameters
    tied = model.cfg.tie_embeddings
    loaded = set()

    with torch.no_grad():
        for name, t in hf.items():
            # tied: lm_head is embed_tokens; check, then skip the duplicate
            if name == "lm_head.weight" and tied:
                if not torch.equal(t, hf["model.embed_tokens.weight"]):
                    raise ValueError(
                        "lm_head.weight differs from embed_tokens, "
                        "but the config says tied"
                    )
                continue

            name = name.removeprefix("model.")
            if name not in sd:
                raise KeyError(f"unexpected weight in checkpoint: {name}")
            if sd[name].shape != t.shape:
                raise ValueError(
                    f"{name}: checkpoint {tuple(t.shape)} "
                    f"vs model {tuple(sd[name].shape)}"
                )
            sd[name].copy_(t)  # also converts dtype (bf16 -> fp32 is exact)
            loaded.add(name)

    expected = set(sd) - ({"lm_head.weight"} if tied else set())
    missing = expected - loaded
    if missing:
        raise ValueError(f"weights missing from checkpoint: {sorted(missing)}")
