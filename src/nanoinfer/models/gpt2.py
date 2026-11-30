"""GPT-2, written from scratch."""

import math
from dataclasses import dataclass

import torch
from torch import nn

from nanoinfer.weights import load_hf_checkpoint


@dataclass
class GPT2Config:
    """Hyperparameters of a GPT-2 model."""

    vocab_size: int = 50257
    context_length: int = 1024
    emb_dim: int = 768
    n_heads: int = 12
    n_layers: int = 12
    qkv_bias: bool = True
    ln_eps: float = 1e-5

    def __post_init__(self):
        if self.emb_dim % self.n_heads != 0:
            raise ValueError(
                f"emb_dim ({self.emb_dim}) must be divisible by n_heads ({self.n_heads})"
            )

    @property
    def head_dim(self):
        """Size of each attention head (768 / 12 = 64 for GPT-2 small)."""
        return self.emb_dim // self.n_heads

    @classmethod
    def gpt2_small(cls):
        """GPT-2 small, the 124M-parameter model."""
        return cls()


class LayerNorm(nn.Module):
    """Layer normalization over the last dimension, as used in GPT-2."""

    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(emb_dim))
        self.bias = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, correction=0)  # divide by N, not N-1
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class GELU(nn.Module):
    """GELU with the tanh approximation."""

    def forward(self, x):
        return (
            0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
        )


class MLP(nn.Module):
    """Feed Forward network, applied to each token separately"""

    def __init__(self, emb_dim):
        super().__init__()
        self.c_fc = nn.Linear(emb_dim, 4 * emb_dim)  # expand 768 -> 3072
        self.gelu = GELU()
        self.c_proj = nn.Linear(4 * emb_dim, emb_dim)  # project back: 3072 -> 768

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class CausalSelfAttention(nn.Module):
    """Multi-head causal Self-attention, with a optional KV cache

    Without cache : x holds the whole sequence, same as before.
    with cache : x holds oly the NEW tokens (prompts in prefill, 1 token in
                decode), old tokens k and v come from the cache.
    """

    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.emb_dim = cfg.emb_dim
        self.c_attn = nn.Linear(
            cfg.emb_dim, 3 * cfg.emb_dim, bias=cfg.qkv_bias
        )  # q, k, v together
        self.c_proj = nn.Linear(cfg.emb_dim, cfg.emb_dim)
        mask = torch.triu(
            torch.ones(cfg.context_length, cfg.context_length, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer(
            "mask", mask, persistent=False
        )  # True = Future position, hide it

    def forward(self, x, cache=None, layer_idx=None):  # (B, T, 768), T
        B, T, C = x.shape

        q, k, v = self.c_attn(x).split(self.emb_dim, dim=-1)  # each (B, T, 768)

        # split 768 into 12 heads of 64, then move heads next to batch

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, 12, T, 64)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if cache is not None:
            # save the ew tokens k, v and get bet old + new for this layer.
            # q is NOT cached: only the new tokens ask questions.
            k, v = cache.update(layer_idx, k, v)  # each (B, 12, T_total, 64)

        T_total = k.shape[2]  # every toke we can look at (old + new)
        start_pos = T_total - T  # seat of the first new toke = tokens already cached

        # rows = new tokens(looking), cols = all tokens(being looked at)
        scores = (
            q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        )  # (B, 12, T, T_total)

        # Take the mask rows for the new tokens' seats, and columns for every seat so far.
        #   prefill (start_pos=0,  T=14): mask[0:14, :14]  -> the usual triangle
        #   decode  (start_pos=14, T=1):  mask[14:15, :15] -> all False, nothing hidden
        scores = scores.masked_fill(
            self.mask[start_pos:T_total, :T_total], float("-inf")
        )  # hide the future tokens with -inf
        weights = torch.softmax(scores, dim=-1)  # each row sums to 1 over T_total keys

        out = weights @ v  # (B, 12, T, T_total) @ (B,12, T_total, 64) -> (B, 12, T, 64)
        out = (
            out.transpose(1, 2).contiguous().view(B, T, C)
        )  # merge heads : (B, T, 768)
        return self.c_proj(out)  # (B, T, 768), same shape as before the cache


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = LayerNorm(cfg.emb_dim, cfg.ln_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = LayerNorm(cfg.emb_dim, cfg.ln_eps)
        self.mlp = MLP(cfg.emb_dim)

    def forward(self, x, cache=None, layer_idx=None):
        x = x + self.attn(self.ln_1(x), cache=cache, layer_idx=layer_idx)  # communicate
        x = x + self.mlp(self.ln_2(x))  # compute (per token no cache needed)
        return x


class GPT2Model(nn.Module):
    """GPT-2 model, token ids in, and next tokens scores (logits) out"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.emb_dim)  # token table
        self.wpe = nn.Embedding(cfg.context_length, cfg.emb_dim)  # position table
        self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = LayerNorm(cfg.emb_dim, cfg.ln_eps)
        self.lm_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying

    def forward(self, idx, cache=None):
        """idx: (B, T) token ids. with cache, idx holds only the NEW tokens."""
        _, T = idx.shape
        # Read ONCE, before any layer runs: layer 0's update would change it.
        start_pos = cache.length if cache is not None else 0
        if start_pos + T > self.cfg.context_length:
            raise ValueError(
                f"sequence length {start_pos + T} exceeds context length {self.cfg.context_length}"
            )
        # New tokens sit after the cached ones: prefill 0..T-1, decode [start_pos]
        pos = torch.arange(start_pos, start_pos + T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for i, block in enumerate(self.h):  # i = this block's slot in the cache
            x = block(x, cache=cache, layer_idx=i)
        x = self.ln_f(x)
        return self.lm_head(x)

    @classmethod
    def from_pretrained(cls, repo_id="openai-community/gpt2"):
        """Build GPT-2 small and load OpenAI's trained weights from the Hub."""
        model = cls(GPT2Config())
        load_hf_weights(model, load_hf_checkpoint(repo_id))
        return model.eval()


_CONV1D_WEIGHTS = (
    "attn.c_attn.weight",
    "attn.c_proj.weight",
    "mlp.c_fc.weight",
    "mlp.c_proj.weight",
)
_SKIP = (".attn.bias", ".attn.masked_bias")  # saved causal masks, not learned weights


def load_hf_weights(model, hf):
    """Copy Hugging Face GPT-2 weights (name -> tensor) into our model, in place."""
    sd = model.state_dict()
    loaded = set()
    with torch.no_grad():
        for name, t in hf.items():
            name = name.removeprefix("transformer.")
            if name.endswith(_SKIP) or name == "lm_head.weight":
                continue
            if name.endswith(_CONV1D_WEIGHTS):
                t = t.t()
            if name not in sd:
                raise KeyError(f"unexpected weight in checkpoint: {name}")
            if sd[name].shape != t.shape:
                raise ValueError(
                    f"{name}: checkpoint {tuple(t.shape)} vs model {tuple(sd[name].shape)}"
                )
            sd[name].copy_(t)
            loaded.add(name)

    missing = set(sd) - loaded - {"lm_head.weight"}
    if missing:
        raise ValueError(f"weights missing from checkpoint: {sorted(missing)}")
